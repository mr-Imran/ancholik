"""Merge the raw datasets into clean shuddho -> dialect pairs and split them.

Reads data/raw/, writes data/processed/{train,val,test}.jsonl. Each line is
    {"src": standard Bangla, "tgt": dialect, "dialect": name, "source": dataset}

All dialects are kept (tagged) so the model can learn from related dialects;
the split is driven by the target dialect so its val/test sets are clean.

The first three datasets (BhashaRup, Dwadash, BanglaRegionalTextCorpus) define
val and test. The datasets added later only add training pairs, so scores stay
comparable with earlier models.

    python src/prepare_data.py [--dialect rangpur] [--seed 13] [--core-only]
"""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Spelling variants of dialect names across datasets -> one canonical name.
DIALECT_ALIASES = {
    "barisal": "barishal", "barishali": "barishal", "bar": "barishal", "kishorgonj": "kishoreganj",
    "chittagonian": "chittagong", "ctg": "chittagong", "sylheti": "sylhet", "syl": "sylhet",
    "noakhailla": "noakhali", "noa": "noakhali", "mym": "mymensingh", "raj": "rajshahi",
}

_SPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([?!,;:।])")
_INVISIBLE = dict.fromkeys(map(ord, "﻿​⁠­"))  # BOM, ZWSP, WJ, soft hyphen
_NOT_LETTER = re.compile(r"[\W_]+", re.UNICODE)
_BANGLA = re.compile(r"[ঀ-৿]")


def clean(text) -> str:
    """Light normalisation. ZWJ/ZWNJ are kept: they change how Bangla renders."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE)
    text = _SPACE.sub(" ", text).strip()
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text)


def split_key(src: str) -> str:
    """Source sentence without punctuation or spaces, so near-identical
    sources ("কেমন আছো ?" / "কেমন আছো?") always land in the same split."""
    return _NOT_LETTER.sub("", src)


def canon(dialect: str) -> str:
    d = dialect.strip().lower()
    return DIALECT_ALIASES.get(d, d)


def load_bhasharup():
    df = pd.read_csv(RAW / "bhasharup" / "Bhasharup_Dataset.csv", encoding="utf-8-sig")
    skip = {"Sentence_ID", "Standard Bangla", "Banglish", "English"}
    for col in df.columns:
        if col in skip:
            continue
        for src, tgt in zip(df["Standard Bangla"], df[col]):
            yield src, tgt, canon(col), "bhasharup"


def load_dwadash():
    df = pd.read_excel(RAW / "dwadash" / "Dwadash.xlsx")
    for col in df.columns:
        if col == "bangla_speech":
            continue
        dialect = canon(col.replace("_bangla_speech", ""))
        for src, tgt in zip(df["bangla_speech"], df[col]):
            yield src, tgt, dialect, "dwadash"


def load_brtc():
    df = pd.read_excel(RAW / "brtc" / "BanglaRegionalTextCorpus.xlsx")
    for src, tgt, label in zip(df["Standard_Bangla_Texts"], df["Regional_Texts"], df["Region_Labels"]):
        yield src, tgt, canon(str(label)), "brtc"


# ---- Added datasets. They only ever add training pairs: see main(). ----

def load_kothon():
    for name, dialect in (("Chittagonian", "chittagong"), ("Sylheti", "sylhet")):
        df = pd.read_excel(RAW / "kothon" / f"{name}.xlsx")
        for src, tgt in zip(df["Standard Bangla"], df[f"{name} Dialect"]):
            yield src, tgt, dialect, "kothon"


def load_onubad():
    for name in ("Sentence", "Clause", "Word"):
        df = pd.read_excel(RAW / "onubad" / f"{name}.xlsx")
        for col in ("Chittagong Language", "Sylhet Language", "Barisal Language"):
            for src, tgt in zip(df["Standard Bangla Lanuguage"], df[col]):
                yield src, tgt, canon(col.split()[0]), "onubad"


def load_fourdialect():
    df = pd.read_csv(RAW / "fourdialect" / "preprocessed_dataset_ready.csv", encoding="utf-8-sig")
    for col in ("sylhet", "chittagong", "barishal", "noakhali"):
        for src, tgt in zip(df["standard_bangla"], df[col]):
            yield src, tgt, col, "fourdialect"


def load_chatgaiyya():
    with open(RAW / "chatgaiyya" / "parallel.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            yield r.get("bn"), r.get("dialect_text"), canon(r["dialect"]), "chatgaiyya"


def load_sylheti5k():
    df = pd.read_csv(RAW / "sylheti5k" / "Bangla Dialect Transaction Dataset_v3.csv", encoding="utf-8-sig")
    for src, tgt in zip(df["Standard Bangla"], df["Bangla Dialects (Sylheti )"]):
        yield src, tgt, "sylhet", "sylheti5k"


def load_sixregion():
    df = pd.read_csv(RAW / "sixregion" / "Bangla_Six_Region_Dialect_Dataset_v3.csv", encoding="utf-8-sig")
    for src, tgt, label in zip(df["Standard Bangla"], df["Regional Dialect"], df["Label"]):
        yield src, tgt, canon(str(label)), "sixregion"


def load_bangladialecto():
    # Only the BanglaDialecto (Noakhali) rows. The file's "ChatgaiyyaBench" rows are all
    # labelled Chittagonian although they mix several dialects, so they are not used.
    df = pd.read_csv(RAW / "bangladialect_ai" / "master_parallel_corpus.csv", encoding="utf-8-sig", low_memory=False)
    df = df[df["source_dataset"] == "BanglaDialecto"]
    for src, tgt, label in zip(df["standard_bangla"], df["dialect_text"], df["language_or_dialect"]):
        yield src, tgt, canon(str(label)), "bangladialecto"


CORE = (load_bhasharup, load_dwadash, load_brtc)
EXTRA = (load_kothon, load_onubad, load_fourdialect, load_chatgaiyya, load_sylheti5k, load_sixregion,
         load_bangladialecto)


def bucket(key: str, seed: int) -> float:
    """Deterministic number in [0, 1) for a split key."""
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dialect", default="rangpur", help="target dialect that drives the split")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--core-only", action="store_true", help="use only the first three datasets")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rows, seen, dropped = [], set(), Counter()
    core_sources = set()
    for loader in CORE if args.core_only else CORE + EXTRA:
        if loader in CORE:
            core_sources.add(loader.__name__.removeprefix("load_"))
        for src, tgt, dialect, source in loader():
            src, tgt = clean(src), clean(tgt)
            if not src or not tgt:
                continue  # blank cell: this sentence has no translation in this dialect
            if not _BANGLA.search(src) or not _BANGLA.search(tgt):
                dropped["no Bangla text"] += 1
                continue
            # Added datasets often repeat a core pair with different punctuation or spacing,
            # so they are also compared with punctuation and spaces removed.
            loose = (dialect, split_key(src), split_key(tgt))
            if (dialect, src, tgt) in seen or (loader in EXTRA and loose in seen):
                dropped["duplicate"] += 1
                continue
            seen.update({(dialect, src, tgt), loose})
            rows.append({"src": src, "tgt": tgt, "dialect": dialect, "source": source})

    if not any(r["dialect"] == args.dialect for r in rows):
        print(f"no pairs for dialect {args.dialect!r}; have: {sorted({r['dialect'] for r in rows})}")
        return 1

    # Only sources that have a target-dialect translation are spread over
    # train/val/test. Every row sharing such a source (any dialect) follows it,
    # so no test source sentence is ever seen in training.
    # Val and test come from the core datasets alone. A pair from an added dataset whose
    # source sentence is held out is dropped, not trained on.
    target_keys = {split_key(r["src"]) for r in rows if r["dialect"] == args.dialect and r["source"] in core_sources}
    splits = {"train": [], "val": [], "test": []}
    for r in rows:
        key = split_key(r["src"])
        name = "train"
        if key in target_keys:
            b = bucket(key, args.seed)
            name = "test" if b < args.test else "val" if b < args.test + args.val else "train"
        if name != "train" and r["source"] not in core_sources:
            dropped["source sentence held out for val/test"] += 1
            continue
        splits[name].append(r)
    rows = [r for items in splits.values() for r in items]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"dropped: {dict(dropped)}")
    print(f"{'dialect':<14}{'train':>8}{'val':>7}{'test':>7}")
    for d in sorted({r["dialect"] for r in rows}, key=lambda d: (d != args.dialect, d)):
        c = [sum(r["dialect"] == d for r in splits[s]) for s in ("train", "val", "test")]
        print(f"{d:<14}{c[0]:>8}{c[1]:>7}{c[2]:>7}")
    print(f"{'total':<14}" + "".join(f"{len(splits[s]):>{w}}" for s, w in (("train", 8), ("val", 7), ("test", 7))))
    tgt_rows = [r for r in rows if r["dialect"] == args.dialect]
    print(f"\ntrain by dataset: {dict(Counter(r['source'] for r in splits['train']))}")
    print(f"{args.dialect} by source: {dict(Counter(r['source'] for r in tgt_rows))}")
    same = sum(r["src"] == r["tgt"] for r in tgt_rows)
    print(f"{args.dialect} pairs where the dialect equals the standard: {same} of {len(tgt_rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
