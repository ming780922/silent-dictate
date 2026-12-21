#!/usr/bin/env python3
"""
Personal fine-tuning of the Chinese lip reader (CNVSRC 2025 baseline) on your
own recordings from the app's record mode.

Only small LoRA adapters inside the conformer encoder (attention + feed-forward
projections) and the CTC head are trained; the 250M base weights stay frozen,
so a few hundred sentences can't wreck the model. At the end the adapters are
merged into the weights and the model is exported to the same zip format the
app imports ("Use your own model (.zip)").

    python3 tools/personalize/train_lora.py \
        --repo CNVSRC2025/VSR \
        --checkpoint model_avg_cncvs_2_3_cnvsrc.pth \
        --data silent-dictate-training-zh.zip \
        --out zh_personal

Writes zh_personal.zip (import into the app) and zh_personal/lora.pt (the
adapters alone, to keep training later with --resume).

Runs on an NVIDIA GPU (cuda), Apple Silicon (mps) or CPU (slow). See README.md.
"""
import argparse
import io
import json
import math
import os
import random
import sys
import time
import zipfile

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # ops MPS lacks run on CPU

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # tools/
from export_cnvsrc_model import build, export_zip  # noqa: E402

MEAN, STD = 0.421, 0.165


# --------------------------------------------------------------------- data

def to_simplified():
    """The model writes simplified characters; recordings are in Traditional (Taiwan)."""
    try:
        from opencc import OpenCC
    except ImportError:
        sys.exit("pip install opencc-python-reimplemented   (or: pip install opencc)")
    for cfg in ("tw2sp", "tw2sp.json", "tw2s", "tw2s.json", "t2s", "t2s.json"):
        try:
            cc = OpenCC(cfg)
            return cc.convert
        except Exception:
            continue
    sys.exit("OpenCC has no tw2s/t2s config")


def read_recordings(paths):
    """Yields (name, text, frames uint8 [T,H,W]) from exported zips or unzipped folders."""
    for path in paths:
        if os.path.isdir(path):
            opener = lambda rel, p=path: open(os.path.join(p, rel), "rb")  # noqa: E731
            manifest = open(os.path.join(path, "manifest.jsonl"), encoding="utf-8").read()
            z = None
        else:
            z = zipfile.ZipFile(path)
            opener = z.open
            manifest = z.read("manifest.jsonl").decode("utf-8")
        for line in manifest.splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            with opener(m["file"]) as f:
                arr = np.load(io.BytesIO(f.read()))
            yield f"{os.path.basename(path)}:{m['file']}", m["text"], arr
        if z:
            z.close()


def encode(text, s2t, char_to_id):
    """Traditional text -> token ids; drops punctuation/spaces, reports characters the model doesn't know."""
    ids, unknown = [], []
    for ch in s2t(text):
        if ch.isspace() or not (ch.isalnum()):
            continue
        i = char_to_id.get(ch)
        if i is None:
            unknown.append(ch)
        else:
            ids.append(i)
    return ids, unknown


def augment(frames):
    """frames float [T,88,88] in 0..1. Small shifts, lighting and time masks, like CNVSRC training."""
    t = frames.shape[0]
    # random shift up to 4 px (CNVSRC random-crops 88 from 96)
    pad = 4
    x = F.pad(frames[None], (pad, pad, pad, pad), mode="replicate")[0]
    dy, dx = random.randint(0, 2 * pad), random.randint(0, 2 * pad)
    x = x[:, dy:dy + 88, dx:dx + 88]
    # lighting: contrast and brightness
    x = (x - 0.5) * random.uniform(0.8, 1.2) + 0.5 + random.uniform(-0.08, 0.08)
    x = x.clamp(0, 1)
    # time masks: up to 0.4 s blacked out per second of video
    n_mask = int((t + 25 - 0.1) // 25)
    for _ in range(n_mask):
        w = random.randrange(0, 10)
        if w == 0 or t - w <= 0:
            continue
        s = random.randrange(0, t - w)
        x[s:s + w] = 0
    return x


def to_input(frames01):
    """[T,88,88] 0..1 -> model input [1,T,1,88,88]."""
    return ((frames01 - MEAN) / STD)[None, :, None]


# --------------------------------------------------------------------- LoRA

class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.A = torch.nn.Parameter(torch.empty(rank, base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale

    def merged(self) -> torch.nn.Linear:
        lin = torch.nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            lin.weight.copy_(self.base.weight + (self.B @ self.A) * self.scale)
            if self.base.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin


TARGETS = ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2", "ctc_lo")


def add_lora(model, rank, alpha, dropout):
    for p in model.parameters():
        p.requires_grad_(False)
    names = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear) and child_name in TARGETS:
                setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout))
                names.append(f"{parent_name}.{child_name}".lstrip("."))
    return names


def merge_lora(model):
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merged())
    return model


def lora_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}


# --------------------------------------------------------------------- eval

def greedy(log_probs, ignore):
    ids = log_probs.argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i not in ignore:
            out.append(i)
        prev = i
    return out


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[-1]


@torch.no_grad()
def evaluate(model, items, device, ignore, vocab, show=0):
    model.eval()
    errs = total = 0
    for k, (name, ids, frames) in enumerate(items):
        lp = model(to_input(frames.to(device))).float().cpu()
        hyp = greedy(lp, ignore)
        errs += edit_distance(hyp, ids)
        total += len(ids)
        if k < show:
            print(f"    {''.join(vocab[i] for i in ids)}  →  {''.join(vocab[i] for i in hyp)}")
    return errs / max(total, 1)


# --------------------------------------------------------------------- main

def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="CNVSRC2025/VSR checkout")
    ap.add_argument("--checkpoint", required=True, help="model_avg_cncvs_2_3_cnvsrc.pth")
    ap.add_argument("--data", required=True, nargs="+", help="exported zip(s) from the app, or unzipped folders")
    ap.add_argument("--out", default="zh_personal")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--accum", type=int, default=8, help="clips per optimizer step")
    ap.add_argument("--val-frac", type=float, default=0.1, help="share of sentences held out to measure accuracy")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--resume", help="lora.pt from an earlier run, to keep training it")
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--no-export", action="store_true", help="train and report only")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    print("device:", device)

    model, vocab = build(a.repo, a.checkpoint)
    char_to_id = {c: i for i, c in enumerate(vocab)}
    ignore = {0, 1, len(vocab) - 1}  # blank, <unk>, <eos>
    s2t = to_simplified()

    items, unknown_all = [], set()
    for name, text, arr in read_recordings(a.data):
        ids, unknown = encode(text, s2t, char_to_id)
        unknown_all.update(unknown)
        if not ids:
            continue
        frames = torch.from_numpy(arr.astype(np.float32) / 255.0)
        if frames.shape[1:] != (88, 88):
            print(f"  skip {name}: frames are {tuple(frames.shape[1:])}, expected 88x88")
            continue
        if len(ids) > frames.shape[0]:
            print(f"  skip {name}: {len(ids)} characters in {frames.shape[0]} frames")
            continue
        items.append((name, ids, frames))
    if unknown_all:
        print("characters the model can't write (left out of the targets):", "".join(sorted(unknown_all)))
    if len(items) < 10:
        sys.exit(f"only {len(items)} usable recordings; record at least ~50 (100-300 is better)")

    random.shuffle(items)
    n_val = max(5, int(len(items) * a.val_frac))
    val, train = items[:n_val], items[n_val:]
    secs = sum(f.shape[0] for _, _, f in items) / 25
    print(f"{len(items)} recordings ({secs / 60:.1f} min): {len(train)} to train, {len(val)} held out")

    names = add_lora(model, a.rank, a.alpha, a.dropout)
    if a.resume:
        missing = model.load_state_dict(torch.load(a.resume, map_location="cpu"), strict=False)
        print("resumed adapters from", a.resume, f"({len(missing.unexpected_keys)} unexpected keys)")
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"LoRA on {len(names)} layers, {sum(p.numel() for p in params) / 1e6:.1f}M trainable parameters")

    print("held-out accuracy before training (examples: truth → read):")
    base_cer = evaluate(model, val, device, ignore, vocab, show=5)
    print(f"  CER {base_cer:.1%}")

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps = math.ceil(len(train) / a.accum) * a.epochs
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

    best_cer, best_state, best_epoch = base_cer, None, 0
    for epoch in range(1, a.epochs + 1):
        # only the adapters train; batch norm and dropout of the frozen model stay in inference mode
        model.eval()
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.drop.train()
        random.shuffle(train)
        t0, total, n = time.time(), 0.0, 0
        opt.zero_grad()
        for k, (name, ids, frames) in enumerate(train):
            x = to_input(augment(frames)).to(device)
            lp = model(x).float().cpu()  # CTC loss runs on CPU (MPS has none)
            target = torch.tensor(ids, dtype=torch.long)
            loss = F.ctc_loss(lp[:, None], target[None], [lp.shape[0]], [len(ids)],
                              blank=0, reduction="mean", zero_infinity=True)
            (loss / a.accum).backward()
            total += loss.item()
            n += 1
            if (k + 1) % a.accum == 0 or k + 1 == len(train):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        cer = evaluate(model, val, device, ignore, vocab)
        mark = ""
        if cer < best_cer:
            best_cer, best_state, best_epoch = cer, lora_state(model), epoch
            mark = "  ← best"
        print(f"epoch {epoch:2d}/{a.epochs}  loss {total / max(n, 1):.3f}  held-out CER {cer:.1%}"
              f"  ({time.time() - t0:.0f}s){mark}")

    if best_state is None:
        print(f"\nno epoch beat the base model (CER {base_cer:.1%}). Record more sentences, or try --lr 2e-4.")
        if not a.no_export:
            print("not exporting; the base model is still the better one")
        return

    model.load_state_dict(best_state, strict=False)
    print(f"\nbest: epoch {best_epoch}, held-out CER {base_cer:.1%} → {best_cer:.1%}")
    print("examples (truth → read):")
    evaluate(model, val, device, ignore, vocab, show=8)

    os.makedirs(a.out, exist_ok=True)
    torch.save(best_state, os.path.join(a.out, "lora.pt"))
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump({"recordings": len(items), "train": len(train), "held_out": len(val),
                   "cer_before": base_cer, "cer_after": best_cer, "best_epoch": best_epoch,
                   "rank": a.rank, "alpha": a.alpha, "lr": a.lr, "epochs": a.epochs}, f, indent=2)
    if a.no_export:
        return

    model = merge_lora(model.cpu()).eval()
    print("exporting merged model…")
    zpath = export_zip(model, vocab, a.out, quantize=not a.no_quantize)
    print(f"\ndone. Copy {zpath} to the phone and import it: Silent Dictate → Lip model → 中文 → Use your own model (.zip)")


if __name__ == "__main__":
    main()
