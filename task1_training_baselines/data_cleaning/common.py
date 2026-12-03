"""Shared helpers for the Task 1 data-cleaning scripts.

Everything here is deterministic: no randomness, no network access,
stable sort orders. Paths are relative to task1_training_baselines/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

try:  # Windows consoles are often not UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent          # task1_training_baselines/
CLEAN_DIR = Path(__file__).resolve().parent            # data_cleaning/
TEST_FILE = ROOT / "test_data_public" / "task1_final_test_public_data_label_by_LLMs.jsonl"
LLM_CACHE_DIR = ROOT / "test_data_public" / "cache_LLM_labels"
LLM_NAMES = ("claude", "gpt", "gemini")
TRAIN_FILE = ROOT / "artifacts" / "public_task1_train.jsonl"

# Outputs that are safe to commit (no gold labels, no HF-derived data)
REPORT_DIR = CLEAN_DIR / "reports"
# Outputs derived from Hugging Face data -> artifacts/ (git-ignored)
TRAIN_OUT_DIR = ROOT / "artifacts" / "cleaned"
# Gold labels and everything derived from them -> gold/ (must be git-ignored)
GOLD_DIR = ROOT / "gold"
# Official dev set: public question files + organizers' gold answers (put both into gold/dev_gold/)
DEV_SRC_DIR = GOLD_DIR / "dev_gold"
DEV_FILE = GOLD_DIR / "dev_gold.jsonl"
# HF parquet cache written by prepare_public_task1_data.py (used to verify repairs against the source)
SOURCE_CACHE_DIR = ROOT / "cache" / "public_sources"

# Same instruction headers as prepare_public_task1_data.py (training prompt format per language)
LANGUAGE_PROMPTS = {
    "arabic": "اقرأ السؤال التالي واختر الإجابة الصحيحة فقط. أجب بحرف الخيار فقط.",
    "hindi": "निम्नलिखित प्रश्न पढ़ें और सही उत्तर चुनें। केवल विकल्प का अक्षर लिखें।",
    "english": "Read the following multiple-choice question and return only the correct option letter.",
    "chinese": "请阅读下面的选择题，并只返回正确选项对应的字母。",
    "spanish": "Lee la siguiente pregunta de opción múltiple y devuelve solo la letra de la respuesta correcta.",
    "greek": "Διάβασε την παρακάτω ερώτηση πολλαπλής επιλογής και επέστρεψε μόνο το γράμμα της σωστής απάντησης.",
}

REQUIRED_FIELDS = ("id", "source", "language", "prompt", "answer", "num_choices", "split")
LETTERS = "ABCDEFGHIJ"

PROMPT_RE = re.compile(r"Question:\n(?P<q>.*?)\n\nOptions:\n(?P<o>.*)\n\nAnswer:\s*$", re.S)
OPTION_LINE_RE = re.compile(r"^(?P<l>[A-J])\s?\.\s?(?P<t>.*)$")

CLASSIFICATION_SOURCES = {"flare_es", "plutus"}


# ----------------------------------------------------------------- I/O
_ESC = re.compile(r'\\(u[0-9a-fA-F]{4}|.)', re.S)


def _repair_json_escapes(line: str) -> str:
    """Double backslashes that start an invalid JSON escape (e.g. LaTeX '\\(')."""
    def fix(m: re.Match) -> str:
        tok = m.group(1)
        if tok[0] in '"\\/bfnrt' or (tok[0] == "u" and len(tok) == 5):
            return m.group(0)
        return "\\\\" + tok
    return _ESC.sub(fix, line)


def read_jsonl(path: Path, tolerant: bool = False) -> tuple[list[dict], list[dict]]:
    """Read a JSONL file. Returns (rows, problems).

    With tolerant=True, lines with invalid backslash escapes are repaired and
    reported in `problems` instead of raising.
    """
    rows, problems = [], []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                if not tolerant:
                    raise ValueError(f"{path}:{lineno}: {e}") from e
                rows.append(json.loads(_repair_json_escapes(line)))
                problems.append({"line": lineno, "id": rows[-1].get("id"), "error": str(e)})
    return rows, problems


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:   # utf-8-sig: opens correctly in Excel
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_test_id(raw_id: str) -> str:
    """LLM caches use the old Hindi ids 'hindi-test-NNN'; the test file uses 'hi-task1-final-test-NNN'."""
    return re.sub(r"^hindi-test-(\d+)$", r"hi-task1-final-test-\1", str(raw_id))


def load_llm_caches() -> tuple[dict[str, dict[str, str]], dict]:
    """Return ({llm: {test_id: answer_letter}}, diagnostics)."""
    answers, diag = {}, {}
    for name in LLM_NAMES:
        path = LLM_CACHE_DIR / f"{name}_task1_final_test_labeled.jsonl"
        raw = path.read_bytes()
        rows, problems = read_jsonl(path, tolerant=True)
        ids = [normalize_test_id(r["id"]) for r in rows]
        answers[name] = {normalize_test_id(r["id"]): str(r.get("answer", "")).strip().upper() for r in rows}
        diag[name] = {
            "file": str(path.relative_to(ROOT)),
            "records": len(rows),
            "newline_count": raw.count(b"\n"),
            "ends_with_newline": raw.endswith(b"\n"),
            "unique_ids": len(set(ids)),
            "ids_renamed_hindi": sum(1 for r in rows if str(r["id"]).startswith("hindi-test-")),
            "invalid_json_escape_lines": problems,
        }
    return answers, diag


# ------------------------------------------------------- prompt parsing
def parse_prompt(prompt: str) -> tuple[str | None, list[tuple[str, str]] | None]:
    """Split a prompt into (question, [(letter, text), ...]). None on failure.

    Option lines start with 'A.' / 'A .'. A line that does not start with a
    letter marker is treated as a continuation of the previous option.
    """
    m = PROMPT_RE.search(prompt or "")
    if not m:
        return None, None
    question = m.group("q")
    options: list[list[str]] = []
    for line in m.group("o").split("\n"):
        om = OPTION_LINE_RE.match(line)
        if om and (not options or LETTERS.index(om.group("l")) == LETTERS.index(options[-1][0]) + 1):
            options.append([om.group("l"), om.group("t")])
        elif options:
            options[-1][1] += "\n" + line
        else:
            return question, None
    return question, [(l, t) for l, t in options]


def split_prompt(prompt: str) -> tuple[str, str, str] | None:
    """(header, question, raw option block) without any assumption about option order."""
    m = PROMPT_RE.search(prompt or "")
    if not m:
        return None
    return prompt[: m.start()], m.group("q"), m.group("o")


def parse_options_any_order(block: str) -> list[list[str]]:
    """Option lines 'X. text' in the order they appear (letters may be out of order or missing).
    Lines without a marker are appended to the previous option."""
    opts: list[list[str]] = []
    for line in block.split("\n"):
        m = OPTION_LINE_RE.match(line)
        if m:
            opts.append([m.group("l"), m.group("t")])
        elif opts:
            opts[-1][1] += "\n" + line
        else:
            opts.append(["?", line])
    return opts


def build_prompt(header: str, question: str, options: list[tuple[str, str]]) -> str:
    """Standard prompt: '<header>Question:\n...\n\nOptions:\nA. ...\n\nAnswer:' (header incl. trailing blank line)."""
    return f"{header}Question:\n{question}\n\nOptions:\n" + "\n".join(f"{l}. {t}" for l, t in options) + "\n\nAnswer:"


def standard_prompt(language: str, question: str, options: list[tuple[str, str]]) -> str:
    """Prompt exactly as prepare_public_task1_data.format_prompt builds it for `language`."""
    return build_prompt(LANGUAGE_PROMPTS[language] + "\n\n", question, options)


_SOFT_MAP = str.maketrans({"–": "-", "—": "-", "‑": "-", "−": "-", "“": '"', "”": '"', "‘": "'", "’": "'"})
SCRIPT_RE = {"chinese": r"[\u4e00-\u9fff]", "arabic": r"[\u0600-\u06ff]", "hindi": r"[\u0900-\u097f]",
             "greek": r"[\u0370-\u03ff]", "english": r"[A-Za-z]", "spanish": r"[A-Za-z]"}


def soft_norm(s: str) -> str:
    """Light normalisation that keeps symbols (x+y != x-y): NFKC, unify dashes/quotes, lower-case,
    collapse spaces, drop final dot."""
    s = unicodedata.normalize("NFKC", s or "").translate(_SOFT_MAP)
    return re.sub(r"\s+", " ", s).strip().lower().rstrip(".").strip()


def script_matches(language: str, text: str) -> bool:
    """True if `text` contains at least one character of the script expected for `language`."""
    pat = SCRIPT_RE.get(language)
    if pat is None or re.search(pat, text or ""):
        return True
    # purely numeric / symbolic text (e.g. "325 × 17 = ?") has no script and is not a mismatch
    # (variables like x, y, I/II and superscripts do not count: a mismatch needs a real word of >= 3 letters)
    word = 0
    for ch in text or "":
        word = word + 1 if unicodedata.category(ch).startswith("L") else 0
        if word >= 3:
            return False
    return True


# ------------------------------------------------------ normalisation
_PUNCT_CATS = ("P", "S")


def normalize_text(s: str) -> str:
    """NFKC, lower-case, drop punctuation/symbols, collapse whitespace."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(" " if unicodedata.category(ch)[0] in _PUNCT_CATS else ch for ch in s)
    return re.sub(r"\s+", " ", s).strip()


def item_text(question: str, options: list[tuple[str, str]] | None) -> str:
    """Question + option texts (without letters) — the text used for duplicate checks."""
    parts = [question or ""] + [t for _, t in (options or [])]
    return normalize_text(" ".join(parts))


def shingles(text: str, n: int = 5) -> set[str]:
    t = text.replace(" ", "")
    if len(t) <= n:
        return {t} if t else set()
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def near_duplicate_pairs(left: list[tuple[str, str]], right: list[tuple[str, str]] | None = None,
                         threshold: float = 0.85, n: int = 5, max_df: int = 300) -> list[tuple[str, str, float]]:
    """Find pairs with character-n-gram Jaccard >= threshold.

    left/right: lists of (key, normalized_text). If right is None, pairs are
    searched inside `left` (key_a < key_b). Candidates come from an inverted
    index over shingles; shingles occurring in more than `max_df` items are
    ignored for candidate generation only (the final score uses all shingles).
    Exact, deterministic, no external dependencies.
    """
    same = right is None
    right = left if same else right
    sl = {k: shingles(t, n) for k, t in left}
    sr = sl if same else {k: shingles(t, n) for k, t in right}
    index: dict[str, list[str]] = defaultdict(list)
    for k, sh in sr.items():
        for s in sh:
            index[s].append(k)
    out = []
    for ka, sha in sl.items():
        if not sha:
            continue
        counts: Counter = Counter()
        for s in sha:
            post = index.get(s, ())
            if len(post) <= max_df:
                counts.update(post)
        need = max(1, int(len(sha) * threshold * 0.5))
        for kb, c in counts.items():
            if same and kb <= ka:
                continue
            if c < need:
                continue
            j = jaccard(sha, sr[kb])
            if j >= threshold:
                out.append((ka, kb, round(j, 4)))
    out.sort()
    return out


# ------------------------------------------------------ validation
def validate_row(r: dict) -> list[str]:
    """Return a list of format problems for one MCQ row (empty list = OK)."""
    issues = []
    for f in REQUIRED_FIELDS:
        v = r.get(f)
        if v is None or (isinstance(v, str) and not v.strip()):
            issues.append(f"missing_or_empty:{f}")
    extra = sorted(set(r) - set(REQUIRED_FIELDS))
    if extra:
        issues.append("unexpected_fields:" + "|".join(extra))
    nc = r.get("num_choices")
    if not isinstance(nc, int) or not (2 <= nc <= len(LETTERS)):
        issues.append(f"bad_num_choices:{nc!r}")
        nc = None
    ans = str(r.get("answer", "")).strip()
    if not re.fullmatch(r"[A-J]", ans):
        issues.append(f"answer_not_a_letter:{ans!r}")
    elif nc and LETTERS.index(ans) >= nc:
        issues.append(f"answer_out_of_range:{ans}>{LETTERS[nc - 1]}")
    q, opts = parse_prompt(r.get("prompt", ""))
    if q is None:
        issues.append("prompt_unparseable")
    else:
        if not q.strip():
            issues.append("empty_question")
        if opts is None:
            issues.append("options_unparseable")
        else:
            letters = "".join(l for l, _ in opts)
            if nc and letters != LETTERS[:nc]:
                issues.append(f"options_mismatch:prompt_has_{letters or 'none'}_num_choices_{nc}")
            for l, t in opts:
                if not t.strip():
                    issues.append(f"empty_option:{l}")
            if ans and re.fullmatch(r"[A-J]", ans) and ans not in letters:
                issues.append(f"answer_not_in_prompt_options:{ans}")
    return issues


def counter_table(rows: list[dict], *keys: str) -> dict:
    c = Counter(tuple(r.get(k) for k in keys) for r in rows)
    return {" | ".join(map(str, k)): v for k, v in sorted(c.items(), key=lambda kv: tuple(map(str, kv[0])))}
