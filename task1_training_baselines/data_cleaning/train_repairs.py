"""Rule-based repairs of training rows whose options were mangled by the parser
in prepare_public_task1_data.py. Every rule only rearranges or splits text
that is already in the row; nothing is invented. Each repair is logged and
afterwards checked against the source parquet files (verify_against_source.py).

  R1  strip a leftover answer label at the end of an option
      ("Answer:", "الإجابة:", "الإجابة الصحيحة:", "答案：")
  R2  options present but out of order (e.g. B, A, C, D) -> sort by letter
      (each letter keeps its own text, so `answer` still points to the same text)
  A1  [arabic_accounting] remove the duplicated "الخيارات:" block (a) b) c) ...) from the
      question when it lists exactly the option texts; drop the Arabic letter prefix
      ("أ. ", "ب. ", ...) that repeats the option letter
  G1  missing letter whose marker is glued inside the previous option
      ("A. 8.00 percent. В. 7.00 percent." with Cyrillic/Latin B) -> split
  Q1  leading option(s) missing in the options block but listed in the question
      ("A, Junior ... / B. ... / C. ...") -> take the missing text from the question
      and remove the list from the question
  B1  question ends with a stray "Options:" header -> remove it
"""

from __future__ import annotations

import re

from common import LETTERS, build_prompt, normalize_text, parse_options_any_order, split_prompt

RESIDUE_RE = re.compile(r"\s*(?:Answer|الإجابة(?:\s*الصحيحة)?|正确答案|答案)\s*[:：]\s*$")
AR_BLOCK_RE = re.compile(r"\n?الخيارات\s*:\s*\n(?P<b>(?:[a-jA-J]\s*[\.\)].*(?:\n|$))+)\s*$")
AR_BLOCK_LINE_RE = re.compile(r"^[a-jA-J]\s*[\.\)]\s*(.*)$")
AR_PREFIX = {"A": "أ", "B": "ب", "C": "ج", "D": "د", "E": "هـ?"}
# letters and their look-alikes (Cyrillic, Greek) used as option markers in the sources
HOMOGLYPHS = {"A": "AАΑ", "B": "BВΒ", "C": "CС", "D": "D", "E": "EЕΕ", "F": "F"}
STRAY_OPTIONS_RE = re.compile(r"\n+\s*Options\s*:\s*$")


def _ar_prefix_re(letter: str) -> re.Pattern:
    return re.compile(rf"^\s*{AR_PREFIX.get(letter, '(?!)')}\s*[\.\-\)]\s*")


def repair_row(r: dict, log) -> bool:
    """Apply R1/R2/A1/G1/Q1/B1 to one row in place. Returns True if the prompt changed."""
    parts = split_prompt(r.get("prompt", ""))
    if not parts:
        return False
    header, q, block = parts
    block_changed = False
    if re.match(r"\s*Options\s*:\s*\n", block):                       # B1 duplicated "Options:" header
        block_changed = True
        block = re.sub(r"^\s*Options\s*:\s*\n", "", block, count=1)
        log(r, "fixed", "B1_duplicated_options_header", "removed second 'Options:' line")
    opts = parse_options_any_order(block)
    if not opts or opts[0][0] == "?":
        return False
    orig = (q, [tuple(o) for o in opts])

    # B1 stray "Options:" at the end of the question
    if STRAY_OPTIONS_RE.search(q):
        q = STRAY_OPTIONS_RE.sub("", q)
        log(r, "fixed", "B1_stray_options_header_in_question", "removed trailing 'Options:' from question")

    # R1 leftover answer labels
    for o in opts:
        if RESIDUE_RE.search(o[1]):
            old = o[1]
            o[1] = RESIDUE_RE.sub("", o[1])
            log(r, "fixed", "R1_answer_label_residue", f"option {o[0]}: {old[-30:]!r} -> {o[1][-30:]!r}")

    # G1 glued options: a letter is missing and its marker sits inside the previous option
    changed = True
    while changed:
        changed = False
        present = [o[0] for o in sorted(opts, key=lambda o: o[0])]
        for i, l in enumerate(present[:-1]):
            nxt = LETTERS[LETTERS.index(l) + 1]
            if nxt in present:
                continue
            o = next(x for x in opts if x[0] == l)
            m = re.search(rf"\s([{HOMOGLYPHS.get(nxt, nxt)}])\s?\.\s+", o[1])
            if m:
                left, right = o[1][: m.start()].rstrip(), o[1][m.end():].strip()
                if left and right:
                    o[1] = left
                    opts.insert(opts.index(o) + 1, [nxt, right])
                    log(r, "fixed", "G1_glued_option_split",
                        f"option {l} split at marker {m.group(1)!r} (U+{ord(m.group(1)):04X}) -> new option {nxt}")
                    changed = True
                    break

    # Q1 leading options missing, but listed in the question
    letters = sorted(o[0] for o in opts)
    if letters and letters[0] != "A":
        missing = list(LETTERS[: LETTERS.index(letters[0])])
        marker = lambda l: re.compile(rf"(?m)^\s*[{HOMOGLYPHS.get(l, l)}]\s*[\.,\)]\s*")
        found = {}
        for l in missing + letters[:1]:
            m = marker(l).search(q, max([x.end() for x in found.values()], default=0))
            if m:
                found[l] = m
        if len(found) == len(missing) + 1:                        # markers for all missing letters + the first present one
            start = found[missing[0]].start()
            tail = normalize_text(q[start:])
            if all(normalize_text(o[1]) in tail for o in opts):   # the list in the question = our options
                seq = missing + letters[:1]
                for l, nxt in zip(seq, seq[1:]):
                    text = re.sub(r"\s+", " ", q[found[l].end(): found[nxt].start()]).strip()
                    opts.append([l, text])
                    log(r, "fixed", "Q1_missing_option_taken_from_question", f"option {l} = {text[:60]!r}")
                q = q[:start].rstrip()

    # A1 arabic_accounting: duplicated options block in the question + Arabic letter prefixes
    if r.get("source") == "arabic_accounting_train":
        m = AR_BLOCK_RE.search(q)
        if m:
            listed = [AR_BLOCK_LINE_RE.match(x).group(1).strip() for x in m.group("b").strip().split("\n")]
            ours = sorted(opts, key=lambda o: o[0])
            same = len(listed) == len(ours) and all(normalize_text(a) == normalize_text(b[1]) for a, b in zip(listed, ours))
            if not same and len(listed) >= 2:
                # The block is the dataset's own option list (a, b, c, ...); the parser broke the options
                # (e.g. "(a) و (b)" inside an option text was read as option markers) -> rebuild from the block.
                opts[:] = [[LETTERS[i], t] for i, t in enumerate(listed)]
                log(r, "fixed", "A1_options_rebuilt_from_block",
                    f"parsed {''.join(o[0] for o in ours)} did not match the {len(listed)} listed options")
            q = q[: m.start()].rstrip()
            log(r, "fixed", "A1_duplicated_options_block_in_question", f"removed block with {len(listed)} options")
        for o in opts:
            new = _ar_prefix_re(o[0]).sub("", o[1], count=1)
            if new != o[1] and new.strip():
                o[1] = new
                log(r, "fixed", "A1_arabic_letter_prefix", f"option {o[0]}")

    # R2 order by letter (only if the letters form A..N without gaps or duplicates)
    letters = [o[0] for o in opts]
    if sorted(letters) == list(LETTERS[: len(letters)]) and letters != sorted(letters):
        log(r, "fixed", "R2_options_reordered", f"{''.join(letters)} -> {''.join(sorted(letters))}")
        opts.sort(key=lambda o: o[0])

    new = (q, [tuple(o) for o in opts])
    if new == orig and not block_changed:
        return False
    r["prompt"] = build_prompt(header, q, [tuple(o) for o in opts])
    if sorted(o[0] for o in opts) == list(LETTERS[: len(opts)]):
        if r.get("num_choices") != len(opts):
            log(r, "fixed", "N1_num_choices_updated", f"{r.get('num_choices')} -> {len(opts)}")
            r["num_choices"] = len(opts)
    return True
