"""Translate standard Bangla into a regional dialect with the trained model. Runs offline.

    python src/translate.py "আমি ভাত খাব"
    python src/translate.py --dialect rangpur < sentences.txt
"""
import argparse
import json
import sys
from pathlib import Path

import torch

import winfix  # noqa: F401  (must run before the model touches the GPU)
from normalizer import normalize  # csebuetnlp/normalizer, required by BanglaT5
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "banglat5-ancholik"


class Translator:
    def __init__(self, model_dir=DEFAULT_MODEL, device=None):
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "ancholik.json").read_text(encoding="utf-8"))
        self.dialects, self.target, self.max_len = meta["dialects"], meta["target"], meta["max_len"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device).eval()

    def translate(self, sentences, dialect=None, batch_size=32, num_beams=4):
        """Translate a list of sentences; returns a list of the same length."""
        prefix = self.dialects[dialect or self.target]
        out = []
        for i in range(0, len(sentences), batch_size):
            batch = [f"{prefix}: {normalize(s)}" for s in sentences[i:i + batch_size]]
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_len).to(self.device)
            with torch.no_grad():
                ids = self.model.generate(**enc, max_length=self.max_len, num_beams=num_beams)
            out += [t.strip() for t in self.tok.batch_decode(ids, skip_special_tokens=True)]
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="sentences to translate; reads lines from stdin if omitted")
    ap.add_argument("--dialect", default=None, help="default: the dialect the model was tuned for")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")

    sentences = args.text or [line.strip() for line in sys.stdin if line.strip()]
    if not sentences:
        ap.error("nothing to translate")
    t = Translator(args.model)
    if args.dialect and args.dialect not in t.dialects:
        ap.error(f"unknown dialect {args.dialect!r}; choose from: {', '.join(sorted(t.dialects))}")
    for line in t.translate(sentences, args.dialect):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
