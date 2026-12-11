"""Download the public parallel datasets into data/raw/.

Each dataset goes into its own folder. Files that already exist are skipped.

    python src/download_data.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
BASE = "https://data.mendeley.com/public-files/datasets"
KOTHON = f"{BASE}/2fv6vf9v2z/files/cd15be5f-c3e9-4283-9ed0-b13e140fa18a/file_downloaded"
ONUBAD = f"{BASE}/6ft99kf89b/files/5fc76ae6-ff1e-4558-8e1b-5c07be32c7da/file_downloaded"

# (folder, filename, url, member to pull out if the download is a zip)
FILES = [
    # BhashaRup v2, CC BY 4.0, doi:10.17632/5h5vkhm9n5.2
    ("bhasharup", "Bhasharup_Dataset.csv",
     f"{BASE}/5h5vkhm9n5/files/e9c5daf4-adf7-4ba7-92d2-f8dd8f79734b/file_downloaded", None),
    # Dwadash v4, CC BY-NC-SA 4.0, doi:10.17632/v9cf66fk2t.4
    ("dwadash", "Dwadash.xlsx",
     f"{BASE}/v9cf66fk2t/files/816ec6e1-a1a4-497e-a103-3cfe080286c1/file_downloaded", "Dwadash.xlsx"),
    # BanglaRegionalTextCorpus v4, CC BY 4.0, doi:10.17632/92r62h4k5k.4
    ("brtc", "BanglaRegionalTextCorpus.xlsx",
     f"{BASE}/92r62h4k5k/files/197160e5-834c-4e38-89aa-a1972134c547/file_downloaded", None),

    # The datasets below only add training pairs (see prepare_data.py).
    # Kothon v4, CC BY 4.0, doi:10.17632/2fv6vf9v2z.4
    ("kothon", "Chittagonian.xlsx", KOTHON, "Chittagonian_Sylheti_dataset/Chittagonian.xlsx"),
    ("kothon", "Sylheti.xlsx", KOTHON, "Chittagonian_Sylheti_dataset/Sylheti.xlsx"),
    # ONUBAD v2, CC BY 4.0, doi:10.17632/6ft99kf89b.2
    ("onubad", "Sentence.xlsx", ONUBAD, "Sentence.xlsx"),
    ("onubad", "Clause.xlsx", ONUBAD, "Clause.xlsx"),
    ("onubad", "Word.xlsx", ONUBAD, "Word.xlsx"),
    # Bangla Regional Dialect-to-Standard Bangla Parallel Corpus v3, CC BY 4.0, doi:10.17632/42gvc83xkg.3
    ("fourdialect", "preprocessed_dataset_ready.csv",
     f"{BASE}/42gvc83xkg/files/cfe57a30-3390-47a1-859a-5596a9af8e04/file_downloaded", None),
    # ChatgaiyyaBench, CC BY 4.0, https://huggingface.co/datasets/AsifZaman1912/ChatgaiyyaBench
    ("chatgaiyya", "parallel.jsonl",
     "https://huggingface.co/datasets/AsifZaman1912/ChatgaiyyaBench/resolve/"
     "a74e2a8db6e6c4224161b5d93460ec35b38b0ffe/corpus/parallel.jsonl", None),
    # A Dataset for Translating Local Bangla (Sylheti) Dialects into Standard Bangla v3, CC BY 4.0,
    # doi:10.17632/5rmskrvh6g.3
    ("sylheti5k", "Bangla Dialect Transaction Dataset_v3.csv",
     f"{BASE}/5rmskrvh6g/files/9b71b2eb-c10e-4424-8224-fb42048ba953/file_downloaded", None),
    # A Balanced Six-Region Dataset for Bangla Dialect Identification v4, CC BY 4.0, doi:10.17632/4gx4y95mn3.4
    ("sixregion", "Bangla_Six_Region_Dialect_Dataset_v3.csv",
     f"{BASE}/4gx4y95mn3/files/1dfc4296-5c19-4e9c-b879-2551e23c67b2/file_downloaded", None),
    # bangladialect-ai, MIT, https://github.com/ekraislam/bangladialect-ai (only its BanglaDialecto rows are used)
    ("bangladialect_ai", "master_parallel_corpus.csv",
     "https://raw.githubusercontent.com/ekraislam/bangladialect-ai/main/data/master_parallel_corpus.csv", None),
]


_fetched: dict[str, bytes] = {}  # an archive that holds several wanted files is downloaded once


def fetch(url: str) -> bytes:
    if url not in _fetched:
        req = urllib.request.Request(url, headers={"User-Agent": "dataset-client"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            _fetched[url] = resp.read()
    return _fetched[url]


def main() -> int:
    for folder, filename, url, zip_member in FILES:
        target = RAW / folder / filename
        if target.exists():
            print(f"skip   {target.relative_to(RAW)} (already there)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        data = fetch(url)
        if zip_member:
            # Read the one member we want by name; never extract paths from the archive.
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                data = zf.read(zip_member)
        target.write_bytes(data)
        print(f"saved  {target.relative_to(RAW)} ({len(data):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
