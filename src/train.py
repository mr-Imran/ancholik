"""Fine-tune BanglaT5 on shuddho -> dialect pairs.

Trains on every dialect in data/processed/train.jsonl, with the dialect named
in a short Bangla prefix on the input, and keeps the checkpoint that scores the
best chrF on the target dialect's validation set.

    python src/train.py [--dialect rangpur] [--epochs 8] [--out models/banglat5-ancholik]
    python src/train.py --max-steps 30 --limit 400     # quick smoke test
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import sacrebleu
import torch

import winfix  # noqa: F401  (must run before the model touches the GPU)
from normalizer import normalize  # csebuetnlp/normalizer, required by BanglaT5
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

# The dialect is named in Bangla so the tokenizer (Bangla-only vocabulary)
# can represent it without adding new tokens.
DIALECT_BN = {
    "rangpur": "রংপুর", "barishal": "বরিশাল", "chittagong": "চট্টগ্রাম",
    "jashore": "যশোর", "khulna": "খুলনা", "kishoreganj": "কিশোরগঞ্জ",
    "mymensingh": "ময়মনসিংহ", "narail": "নড়াইল", "narsingdi": "নরসিংদী",
    "noakhali": "নোয়াখালী", "pabna": "পাবনা", "rajshahi": "রাজশাহী",
    "sylhet": "সিলেট", "tangail": "টাঙ্গাইল", "bogura": "বগুড়া", "cumilla": "কুমিল্লা",
}


def make_input(src: str, dialect: str) -> str:
    return f"{DIALECT_BN[dialect]}: {normalize(src)}"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Pairs(Dataset):
    def __init__(self, rows, tokenizer, max_len):
        self.rows, self.tok, self.max_len = rows, tokenizer, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        enc = self.tok(make_input(r["src"], r["dialect"]), max_length=self.max_len, truncation=True)
        enc["labels"] = self.tok(text_target=normalize(r["tgt"]), max_length=self.max_len, truncation=True)["input_ids"]
        return enc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="csebuetnlp/banglat5")
    ap.add_argument("--dialect", default="rangpur", help="dialect used to pick the best checkpoint")
    ap.add_argument("--only-target", action="store_true", help="train on the target dialect alone")
    ap.add_argument("--out", default=str(ROOT / "models" / "banglat5-ancholik"))
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--fp16", action="store_true", help="mixed precision; T5 can be unstable with it")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke test)")
    ap.add_argument("--limit", type=int, default=0, help="use only this many training rows (smoke test)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    train = read_jsonl(DATA / "train.jsonl")
    val = [r for r in read_jsonl(DATA / "val.jsonl") if r["dialect"] == args.dialect]
    if args.only_target:
        train = [r for r in train if r["dialect"] == args.dialect]
    if args.limit:
        target = [r for r in train if r["dialect"] == args.dialect]
        train, val = target[: args.limit], val[: max(20, args.limit // 10)]
    print(f"train {len(train):,} pairs, val {len(val):,} {args.dialect} pairs, "
          f"device {'cuda: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    def compute_metrics(pred):
        ids, labels = pred.predictions, pred.label_ids
        ids = np.where(ids < 0, tok.pad_token_id, ids)
        labels = np.where(labels < 0, tok.pad_token_id, labels)
        hyp = [h.strip() for h in tok.batch_decode(ids, skip_special_tokens=True)]
        ref = [r.strip() for r in tok.batch_decode(labels, skip_special_tokens=True)]
        return {
            "chrf": sacrebleu.corpus_chrf(hyp, [ref]).score,
            "bleu": sacrebleu.corpus_bleu(hyp, [ref]).score,
            "exact": 100 * sum(h == r for h, r in zip(hyp, ref)) / len(ref),
        }

    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(len(train) / args.batch) * args.epochs
    warmup = int(0.05 * total_steps)
    targs = Seq2SeqTrainingArguments(
        output_dir=args.out + "-checkpoints",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        learning_rate=args.lr,
        warmup_steps=warmup,
        weight_decay=0.01,
        label_smoothing_factor=0.1,
        fp16=args.fp16 and torch.cuda.is_available(),
        eval_strategy="steps" if args.max_steps > 0 else "epoch",
        save_strategy="steps" if args.max_steps > 0 else "epoch",
        eval_steps=args.max_steps if args.max_steps > 0 else None,
        save_steps=args.max_steps if args.max_steps > 0 else 500,
        logging_steps=10 if args.max_steps > 0 else 100,
        predict_with_generate=True,
        generation_max_length=args.max_len,
        generation_num_beams=4,
        load_best_model_at_end=True,
        metric_for_best_model="chrf",
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",
        seed=args.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=Pairs(train, tok, args.max_len),
        eval_dataset=Pairs(val, tok, args.max_len),
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    print("best checkpoint on val:", {k: round(v, 2) for k, v in metrics.items() if k in ("eval_chrf", "eval_bleu", "eval_exact")})

    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    with open(Path(args.out) / "ancholik.json", "w", encoding="utf-8") as f:
        json.dump({"base_model": args.model, "dialects": DIALECT_BN, "target": args.dialect,
                   "max_len": args.max_len, "val": metrics}, f, ensure_ascii=False, indent=2)
    print("saved to", args.out)

    print("\nsamples (source -> model | reference):")
    model.eval()
    for r in val[:8]:
        enc = tok(make_input(r["src"], r["dialect"]), return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_length=args.max_len, num_beams=4)
        print(f"  {r['src']} -> {tok.decode(out[0], skip_special_tokens=True)} | {r['tgt']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
