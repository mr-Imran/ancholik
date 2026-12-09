"""Score the trained model on the held-out test split.

Also scores "copy the input unchanged" so the numbers have a reference point:
standard Bangla and its dialects share many words, so copying already scores
well above zero.

    python src/evaluate.py [--dialect rangpur] [--split test] [--show 15]
"""
import argparse
import json
import sys
from pathlib import Path

import sacrebleu
from normalizer import normalize

from translate import DEFAULT_MODEL, Translator

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"


def score(hyp, ref):
    return {
        "chrF": sacrebleu.corpus_chrf(hyp, [ref]).score,
        "BLEU": sacrebleu.corpus_bleu(hyp, [ref]).score,
        "exact %": 100 * sum(h == r for h, r in zip(hyp, ref)) / len(ref),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dialect", default="rangpur")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--show", type=int, default=15, help="sample translations to print")
    ap.add_argument("--out", default=None, help="write every prediction to this JSONL file")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    with open(DATA / f"{args.split}.jsonl", encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["dialect"] == args.dialect]
    src = [r["src"] for r in rows]
    ref = [normalize(r["tgt"]).strip() for r in rows]
    hyp = Translator(args.model).translate(src, args.dialect)
    copy = [normalize(s).strip() for s in src]

    print(f"{args.dialect} {args.split}: {len(rows)} pairs")
    print(f"{'':<12}{'chrF':>8}{'BLEU':>8}{'exact %':>9}")
    for name, h in (("copy input", copy), ("model", hyp)):
        s = score(h, ref)
        print(f"{name:<12}{s['chrF']:>8.1f}{s['BLEU']:>8.1f}{s['exact %']:>9.1f}")
    print("\nby dataset (model chrF / copy chrF):")
    for source in sorted({r["source"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["source"] == source]
        pick = lambda xs: [xs[i] for i in idx]
        print(f"  {source:<10}{len(idx):>5} pairs  {score(pick(hyp), pick(ref))['chrF']:.1f} / {score(pick(copy), pick(ref))['chrF']:.1f}")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            for r, h in zip(rows, hyp):
                f.write(json.dumps({**r, "model": h}, ensure_ascii=False) + "\n")
    step = max(1, len(rows) // max(1, args.show))
    print("\nsamples:")
    for i in range(0, len(rows), step)[: args.show]:
        print(f"  shuddho : {src[i]}\n  model   : {hyp[i]}\n  dataset : {ref[i]}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
