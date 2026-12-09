# ancholik

Offline translator from শুদ্ধ (standard) Bangla to আঞ্চলিক (regional) Bangla dialects.

First target dialect: **Rangpur (রংপুরী)**.

```
আমি ভাত খাব  →  মুই ভাত খাইম
```

## Status

Data step done. Nothing is trained yet.

## Plan

1. Collect and merge public parallel datasets that include Rangpur (BhashaRup, Dwadash, BanglaRegionalTextCorpus).
2. Fine-tune BanglaT5 (`csebuetnlp/banglat5`) on shuddho → Rangpuri, on a local GPU.
3. Build a word-substitution lexicon baseline from the same pairs.
4. Evaluate both with chrF and BLEU on a held-out test split.
5. Ship a command-line tool that runs fully offline.

## Data

| Dataset | Licence | Rangpur pairs |
|---|---|---|
| [BhashaRup](https://data.mendeley.com/datasets/5h5vkhm9n5/2) | CC BY 4.0 | 2,500 |
| [Dwadash](https://data.mendeley.com/datasets/v9cf66fk2t/4) | CC BY-NC-SA 4.0 | 1,155 |
| [BanglaRegionalTextCorpus](https://data.mendeley.com/datasets/92r62h4k5k/4) | CC BY 4.0 | 1,446 |

Because Dwadash is non-commercial and share-alike, anything trained on the merged data carries those terms too.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python src\download_data.py
.venv\Scripts\python src\prepare_data.py
```

This writes `data/processed/{train,val,test}.jsonl`. All 14 dialects are kept and tagged; the split is by source sentence, so no Rangpur test sentence appears in training in any dialect.

## Layout

```
data/raw/        downloaded datasets (not committed)
data/processed/  merged and split pairs (not committed)
src/             code
models/          trained checkpoints (not committed)
```
