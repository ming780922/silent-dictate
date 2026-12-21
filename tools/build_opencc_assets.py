#!/usr/bin/env python3
"""
Builds the Simplified -> Traditional (Taiwan) tables the app uses to turn the
Chinese lip reader's output (simplified characters) into zh-TW text.

Source: OpenCC (https://github.com/BYVoid/OpenCC, Apache-2.0), data/dictionary.
The chain mirrors OpenCC's s2twp.json:
  1. s2t : STPhrases + STCharacters   (longest match)
  2. tw  : TWPhrases + TWVariantsPhrases + TWVariants (longest match)

Only phrases made entirely of characters the model can output are kept, which
shrinks STPhrases a lot without changing any conversion the app can hit.

    git clone --depth 1 https://github.com/BYVoid/OpenCC /tmp/OpenCC
    python3 tools/build_opencc_assets.py --opencc /tmp/OpenCC \
        --vocab path/to/vocab.txt --out app/src/main/assets/opencc
"""
import argparse
import os


def read_dict(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            key, _, vals = line.rstrip("\n").partition("\t")
            vals = vals.split(" ")
            if key and vals and vals[0] and key not in out:
                out[key] = vals[0]  # OpenCC takes the first candidate
    return out


def write(path, table):
    with open(path, "w", encoding="utf-8") as f:
        for k in sorted(table):
            if table[k] != k:
                f.write(f"{k}\t{table[k]}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opencc", required=True, help="OpenCC checkout")
    ap.add_argument("--vocab", help="model vocab.txt; limits phrases to its characters")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = os.path.join(a.opencc, "data", "dictionary")

    chars = None
    if a.vocab:
        with open(a.vocab, encoding="utf-8") as f:
            chars = {t.strip() for t in f if len(t.strip()) == 1}

    def ok(key):
        return chars is None or all(c in chars for c in key)

    s2t = {k: v for k, v in read_dict(os.path.join(d, "STPhrases.txt")).items() if ok(k)}
    for k, v in read_dict(os.path.join(d, "STCharacters.txt")).items():
        s2t.setdefault(k, v)

    tw = {}
    for name in ("TWPhrases.txt", "TWVariantsPhrases.txt", "TWVariants.txt"):
        for k, v in read_dict(os.path.join(d, name)).items():
            tw.setdefault(k, v)

    os.makedirs(a.out, exist_ok=True)
    write(os.path.join(a.out, "s2t.txt"), s2t)
    write(os.path.join(a.out, "t2tw.txt"), tw)
    print(f"s2t: {len(s2t)} entries, t2tw: {len(tw)} entries -> {a.out}")


if __name__ == "__main__":
    main()
