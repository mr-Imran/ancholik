# ancholik

Offline translator from শুদ্ধ (standard) Bangla to আঞ্চলিক (regional) Bangla dialects.

First target dialect: **Rangpur (রংপুরী)**.

```
আমি ভাত খাব  →  মুই ভাত খাইম
```

## Status

Early setup. Nothing is trained yet.

## Plan

1. Collect and merge public parallel datasets that include Rangpur (BhashaRup, Dwadash, BanglaRegionalTextCorpus).
2. Fine-tune BanglaT5 (`csebuetnlp/banglat5`) on shuddho → Rangpuri, on a local GPU.
3. Build a word-substitution lexicon baseline from the same pairs.
4. Evaluate both with chrF and BLEU on a held-out test split.
5. Ship a command-line tool that runs fully offline.

## Layout

```
data/raw/        downloaded datasets (not committed)
data/processed/  merged and split pairs (not committed)
src/             code
models/          trained checkpoints (not committed)
```
