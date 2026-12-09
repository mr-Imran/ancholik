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
]


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-client"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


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
