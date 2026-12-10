"""Download FreshRetailNet-50K v1.0 and verify the official SHA-256 hashes."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


RAW = Path(__file__).resolve().parent / "data" / "raw"
SOURCE = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K"
HASHES = {
    "train": "6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d",
    "eval": "1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(split):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{split}.parquet"
    if path.is_file() and sha256(path) == HASHES[split]:
        print(f"Verified {path}", flush=True)
        return
    url = f"{SOURCE}/resolve/01a4be6/data/{path.name}"
    print(f"Downloading {split} ...", flush=True)
    with tempfile.NamedTemporaryFile(dir=RAW, suffix=".part", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        if sha256(partial) != HASHES[split]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        partial.replace(path)
        print(f"Verified {path}", flush=True)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    for split_name in HASHES:
        download(split_name)
