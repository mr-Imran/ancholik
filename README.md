# ancholik

Offline translator from শুদ্ধ (standard) Bangla to আঞ্চলিক (regional) Bangla dialects.

Measured dialects so far: **Rangpur (রংপুরী)** and **Noakhali (নোয়াখালী)**.

```
আমি ভাত খাব  →  মুই ভাত খাইম     (Rangpur)
আমি ভাত খাব  →  অ্যাঁই ভাত খাইয়ুম  (Noakhali)
```

## Status

The model is in its second version. It covers 16 dialects; Rangpur and Noakhali have been evaluated, the other 14 have not. The model file is not in this repo.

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

Seven more datasets add training pairs only, mostly for Chittagong and Sylhet (504 of them Rangpur):

- [Kothon](https://data.mendeley.com/datasets/2fv6vf9v2z/4), CC BY 4.0
- [ONUBAD](https://data.mendeley.com/datasets/6ft99kf89b/2), CC BY 4.0
- [Bangla Regional Dialect-to-Standard Bangla Parallel Corpus](https://data.mendeley.com/datasets/42gvc83xkg/3), CC BY 4.0
- [ChatgaiyyaBench](https://huggingface.co/datasets/AsifZaman1912/ChatgaiyyaBench), CC BY 4.0
- [A Dataset for Translating Local Bangla (Sylheti) Dialects into Standard Bangla](https://data.mendeley.com/datasets/5rmskrvh6g/3), CC BY 4.0
- [A Balanced Six-Region Dataset for Bangla Dialect Identification](https://data.mendeley.com/datasets/4gx4y95mn3/4), CC BY 4.0
- [bangladialect-ai](https://github.com/ekraislam/bangladialect-ai), MIT; only its BanglaDialecto rows

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python src\download_data.py
.venv\Scripts\python src\prepare_data.py
```

This writes `data/processed/{train,val,test}.jsonl`. All 16 dialects are kept and tagged; the split is by source sentence, so no Rangpur test sentence appears in training in any dialect.

Validation and test pairs come only from the three datasets in the table; training has 91,224 pairs from all ten. `prepare_data.py --core-only` uses the first three alone (48,599 training pairs, 14 dialects), which is what the first version of the model was trained on.

## Use it offline

Put the trained model in `models/banglat5-ancholik/`, then:

```
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements-train.txt
.venv\Scripts\python src\translate.py "আমি ভাত খাব"
```

```
মুই ভাত খাইম
```

It also reads one sentence per line from standard input. After the install, nothing is fetched from the network. Tested on Windows 10, Python 3.14, torch 2.11.0+cu128, RTX 5060; it falls back to the CPU when there is no GPU.

### Web UI

Double-click `run.bat`, or run `.venv\Scripts\python src\app.py`. It loads the model once and opens http://127.0.0.1:7860/ in your browser. The page is served only to this computer and needs no extra packages. Text longer than one sentence is split at `।`, `?` and `!` and translated sentence by sentence.

### Online demo

Live at https://huggingface.co/spaces/mrimranbd/ancholik, with the model at https://huggingface.co/mrimranbd/banglat5-ancholik.

The demo is a static page (`web/`) that runs an 8-bit ONNX copy of the model in the visitor's browser with transformers.js, so it needs no server. The first visit downloads about 265 MB; after that the browser keeps it. On the Rangpur test set this version scores chrF 53.0 and BLEU 20.8, against 54.0 and 22.7 for the full model; on Noakhali, 60.0 and 24.9 against 61.0 and 26.8.

```
python hub/export_onnx.py          # see the notes at the top of the file
python hub/build_normalizer.py     # JavaScript port of the text normalizer
.venv\Scripts\hf auth login
.venv\Scripts\python hub\deploy.py
```

`src/app.py --public` is a server version of the same UI, with rate limits, for hosts that can run Python.

The model is released under CC BY-NC-SA 4.0, because BanglaT5 and Dwadash both are.

## Training and results

```
pip install -r requirements-train.txt
python src/train.py          # about 3 h 30 min on a Kaggle T4
python src/evaluate.py       # add --dialect noakhali for another dialect
python src/translate.py "আমি ভাত খাব"
```

BanglaT5 fine-tuned for 8 epochs on all 16 dialects (91,224 pairs), with the dialect named in a prefix on the input. Scores on the held-out test pairs:

| Dialect | Test pairs | | chrF | BLEU | Exact match |
|---|---|---|---|---|---|
| Rangpur | 533 | Copy the input unchanged | 41.3 | 10.2 | 0.8% |
| | | Model | 54.8 | 23.4 | 5.4% |
| Noakhali | 442 | Copy the input unchanged | 44.9 | 9.5 | 0.7% |
| | | Model | 60.3 | 24.8 | 4.3% |

By dataset, Rangpur chrF is 69.0 on BhashaRup, 43.9 on Dwadash and 39.4 on BanglaRegionalTextCorpus. The last two have looser, noisier reference translations. Noakhali chrF is 59.1 on BhashaRup and 61.5 on Dwadash.

The checkpoint was picked on the Rangpur validation set. The other 14 dialects are in the training data but have not been measured. Bogura and Cumilla have about 580 training pairs each and no test pairs.

The first version, trained on the three core datasets only (48,599 pairs), scored 54.0 / 22.7 / 5.1% on Rangpur and 61.0 / 26.8 / 4.3% on Noakhali, so the extra data changed these two dialects very little.

## Licence

- **Code:** MIT, see `LICENSE`.
- **`web/normalizer.js`:** CC BY-NC-SA 4.0, because it is generated from the tables of [csebuetnlp/normalizer](https://github.com/csebuetnlp/normalizer), which carries that licence.
- **Model:** CC BY-NC-SA 4.0 (non-commercial), because BanglaT5 and the Dwadash dataset both are. It is not in this repo.
- **Datasets:** each under its own licence, listed in the Data section above. They are downloaded, not redistributed here.

## Layout

```
data/raw/        downloaded datasets (not committed)
data/processed/  merged and split pairs (not committed)
src/             code
web/             browser demo (static page)
hub/             model card, Space card, export and deploy scripts
models/          trained checkpoints (not committed)
```
