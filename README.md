# ancholik

Offline translator from শুদ্ধ (standard) Bangla to আঞ্চলিক (regional) Bangla dialects.

First target dialect: **Rangpur (রংপুরী)**.

```
আমি ভাত খাব  →  মুই ভাত খাইম
```

## Status

A first Rangpur model is trained and evaluated. The model file is not in this repo.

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

The demo is a static page (`web/`) that runs an 8-bit ONNX copy of the model in the visitor's browser with transformers.js, so it needs no server. The first visit downloads about 265 MB; after that the browser keeps it. On the test set this version scores chrF 53.0 and BLEU 20.8, against 54.0 and 22.7 for the full model.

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
python src/train.py          # about 2 h 10 min on a Colab T4
python src/evaluate.py
python src/translate.py "আমি ভাত খাব"
```

BanglaT5 fine-tuned for 8 epochs on all 14 dialects (48,599 pairs), with the dialect named in a prefix on the input. Scores on the 533 held-out Rangpur test pairs:

| | chrF | BLEU | Exact match |
|---|---|---|---|
| Copy the input unchanged | 41.3 | 10.2 | 0.8% |
| Model | 54.0 | 22.7 | 5.1% |

By dataset, model chrF is 68.3 on BhashaRup, 43.8 on Dwadash and 37.4 on BanglaRegionalTextCorpus. The last two have looser, noisier reference translations.

## Licence

- **Code:** MIT, see `LICENSE`.
- **`web/normalizer.js`:** CC BY-NC-SA 4.0, because it is generated from the tables of [csebuetnlp/normalizer](https://github.com/csebuetnlp/normalizer), which carries that licence.
- **Model:** CC BY-NC-SA 4.0 (non-commercial), because BanglaT5 and the Dwadash dataset both are. It is not in this repo.
- **Datasets:** each under its own licence, listed in the table above. They are downloaded, not redistributed here.

## Layout

```
data/raw/        downloaded datasets (not committed)
data/processed/  merged and split pairs (not committed)
src/             code
web/             browser demo (static page)
hub/             model card, Space card, export and deploy scripts
models/          trained checkpoints (not committed)
```
