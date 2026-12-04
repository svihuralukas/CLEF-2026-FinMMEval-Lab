"""Shared paths and helpers for the Slovak NBS dataset pipeline (all paths relative to slovak_dataset/)."""

from __future__ import annotations

import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = Path(__file__).resolve().parent.parent          # slovak_dataset/
# Current source (used by run_all.py): XML is the primary source, the PDF is used only for the spot check
SOURCE_VERSION = "2025-12-18"
RAW_XML = BASE / "raw" / f"otazky-{SOURCE_VERSION}.xml"
RAW_PDF = BASE / "raw" / f"otazky-{SOURCE_VERSION}.pdf"
SOURCE_URL = "https://regfap.nbs.sk/skusky/otazky"
SOURCE_NAME = f"nbs_odborna_skuska_{SOURCE_VERSION}"
ID_PREFIX = "sk-nbs-2025-"
# Previous version, kept for the legacy PDF parser (parse_pdf.py); not used by run_all.py
RAW_PDF_2023 = BASE / "raw" / "otazky-2023-08-05.pdf"
SOURCE_URL_2023 = "https://regfap.nbs.sk/static/otazky/otazky-2023-08-05.pdf"
DATA = BASE / "data"
REPORTS = BASE / "reports"
ANNOT = BASE / "annotation"
INTERIM = DATA / "interim"
SEED = 42
LETTERS = "ABCDE"

# Same instruction header as the FinMMEval Task 1 test file (identical English template for every language)
PROMPT_HEADER = "Read the following multiple-choice question and return only the correct option letter."

SECTORS = {  # PDF section title -> short sector code
    "Všeobecná časť": "vseobecna_cast",
    "Sektor poistenia alebo zaistenia": "poistenie_zaistenie",
    "Sektor kapitálového trhu": "kapitalovy_trh",
    "Sektor prijímania vkladov": "vklady",
    "Sektor poskytovania úverov": "uvery",
    "Sektor doplnkového dôchodkového sporenia": "dds",
    "Sektor starobného dôchodkového sporenia": "sds",
}
LEVELS = {"otázky pre stredný stupeň": "stredny", "otázky pre vyšší stupeň": "vyssi"}
XML_SECTORS = {"Vse": "vseobecna_cast", "PaZ": "poistenie_zaistenie", "KT": "kapitalovy_trh", "Vkl": "vklady",
               "Uv": "uvery", "DDS": "dds", "SDS": "sds"}
SECTOR_NAMES = {v: k for k, v in SECTORS.items()}


def build_prompt(question: str, options: list[str]) -> str:
    return (f"{PROMPT_HEADER}\n\nQuestion:\n{question}\n\nOptions:\n"
            + "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(options)) + "\n\nAnswer:")


def norm(s: str) -> str:
    """Normalisation for duplicate detection: NFKC, lower-case, no punctuation, single spaces."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def read_jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(p: Path, rows: list[dict], fields: list[str]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:     # utf-8-sig: opens correctly in Excel
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))
