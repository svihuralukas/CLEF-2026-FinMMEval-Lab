#!/usr/bin/env python3
"""Download the official NBS question bank (version 2025-12-18) into slovak_dataset/raw/ and verify its SHA-256.

The question texts belong to Národná banka Slovenska ("Všetky práva vyhradené"), so they are not redistributed
in this repository. Run this script, then `python slovak_dataset/scripts/run_all.py` rebuilds the exact dataset.

    python slovak_dataset/scripts/download_source.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

from common import BASE, SOURCE_VERSION

FILES = {  # file name -> expected SHA-256 of the version used to build the dataset
    f"otazky-{SOURCE_VERSION}.xml": "a43bdeed9723e63cb91e9d186f9f102885021f0e334bc5654919727395ca7279",
    f"otazky-{SOURCE_VERSION}.pdf": "8d668f6b7d6e6815818de47871b4952b4970ed4ab571beab8587ec67718098f0",
}
URL = "https://regfap.nbs.sk/static/otazky/{name}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    raw = BASE / "raw"
    raw.mkdir(exist_ok=True)
    ok = True
    for name, expected in FILES.items():
        path = raw / name
        if not path.exists():
            print(f"[download] {URL.format(name=name)}")
            urllib.request.urlretrieve(URL.format(name=name), path)
        got = sha256(path)
        if got == expected:
            print(f"[ok] {name} sha256 matches")
        else:
            ok = False
            print(f"[MISMATCH] {name}: {got} != {expected}\n"
                  f"  NBS may have replaced the file; the dataset can only be rebuilt exactly from the original version.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
