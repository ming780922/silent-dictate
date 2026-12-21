#!/usr/bin/env python3
"""
Exports the CNVSRC 2025 Mandarin lip-reading baseline to the model zip the
app imports (model.onnx + config.json + vocab.txt).

Only the conformer encoder and its CTC head are exported: the app decodes CTC
on the phone (beam search), like the English Auto-AVSR model.

    git clone --depth 1 https://github.com/liu12366262626/CNVSRC2025
    # weights: https://huggingface.co/ReflectionL/CNVSRC2025Baseline
    pip install torch onnx onnxruntime onnxscript
    python3 tools/export_cnvsrc_model.py \
        --repo CNVSRC2025/VSR \
        --checkpoint model_avg_cncvs_2_3_cnvsrc.pth \
        --out zh_model

The weights and their code are for non-commercial / benchmarking use only
(see the CNVSRC2025 license).

Input  : video [1, T, 1, 88, 88] gray mouth crops, (x/255 - 0.421) / 0.165, 25 fps
Output : log_probs [T, 4470] (0 = blank, 1 = <unk>, 2..4467 = characters, 4469 = <eos>)
"""
import argparse
import json
import os
import shutil
import sys
import zipfile
from types import SimpleNamespace

import torch

# visual_backbone of conf/train_cnvsrc-*.yaml
BACKBONE = dict(
    adim=768, aheads=12, eunits=3072, elayers=12, transformer_input_layer="conv3d",
    dropout_rate=0.1, transformer_attn_dropout_rate=0.1,
    transformer_encoder_attn_layer_type="rel_mha", macaron_style=True, use_cnn_module=True,
    cnn_module_kernel=31, zero_triu=False, a_upsample_ratio=1, relu_type="swish",
    ddim=768, dheads=12, dunits=3072, dlayers=6, r_dlayers=3, lsm_weight=0.1,
    transformer_length_normalized_loss=False, mtlalpha=0.1, mtlbeta=0.3,
    ctc_type="builtin", rel_pos_type="latest",
)


class CtcLipReader(torch.nn.Module):
    """video [1, T, 1, 88, 88] -> CTC log-probs [T, V]."""

    def __init__(self, e2e):
        super().__init__()
        self.encoder = e2e.encoder
        self.ctc_lo = e2e.ctc.ctc_lo

    def forward(self, video):
        x, _ = self.encoder(video, None)
        return torch.log_softmax(self.ctc_lo(x), dim=-1)[0]


def load_vocab(repo):
    units = open(os.path.join(repo, "datamodule", "char_units.txt"), encoding="utf-8").read().splitlines()
    return ["<blank>"] + [u.split()[0] for u in units] + ["<eos>"]


def build(repo, checkpoint):
    sys.path.insert(0, os.path.abspath(repo))
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E

    vocab = load_vocab(repo)
    e2e = E2E(len(vocab), SimpleNamespace(**BACKBONE))
    state = torch.load(checkpoint, map_location="cpu")
    if "state_dict" in state:  # lightning checkpoint
        state = {k.removeprefix("model."): v for k, v in state["state_dict"].items()}
    e2e.load_state_dict(state)
    return CtcLipReader(e2e).eval(), vocab


def export_zip(model, vocab, out, quantize=True):
    """Writes <out>/model.onnx + config.json + vocab.txt and <out>.zip (the file the app imports)."""
    model = model.eval()
    os.makedirs(out, exist_ok=True)
    fp32 = os.path.join(out, "model.fp32.onnx")
    dummy = torch.randn(1, 50, 1, 88, 88)
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy,), fp32,
            input_names=["video"], output_names=["log_probs"],
            dynamic_axes={"video": {1: "time"}, "log_probs": {0: "time"}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )

    final = os.path.join(out, "model.onnx")
    if not quantize:
        shutil.move(fp32, final)
    else:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        # MatMul/Gemm only: quantizing the 3D-conv front end and conformer convs
        # too saves ~90 MB but visibly changes the readings
        quantize_dynamic(fp32, final, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
        os.remove(fp32)
        for f in os.listdir(out):  # external-data leftovers of the fp32 graph
            if f.endswith(".data"):
                os.remove(os.path.join(out, f))

    with open(os.path.join(out, "vocab.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(vocab) + "\n")
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({
            "language": "zh-Hans",
            "input_name": "video",
            "output_name": "log_probs",
            "input_shape": [1, -1, 1, 88, 88],
            "input_order": "ntchw",
            "mean": 0.421,
            "std": 0.165,
            "blank_id": 0,
            "ignore": ["<blank>", "<unk>", "<eos>"],
        }, f, indent=2)

    zpath = out.rstrip("/") + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for name in ("model.onnx", "config.json", "vocab.txt"):
            z.write(os.path.join(out, name), name)
    print("wrote", zpath, f"{os.path.getsize(zpath) / 2**20:.0f} MB")
    return zpath


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="CNVSRC2025/VSR checkout")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="zh_model")
    ap.add_argument("--no-quantize", action="store_true")
    a = ap.parse_args()

    model, vocab = build(a.repo, a.checkpoint)
    export_zip(model, vocab, a.out, quantize=not a.no_quantize)


if __name__ == "__main__":
    main()
