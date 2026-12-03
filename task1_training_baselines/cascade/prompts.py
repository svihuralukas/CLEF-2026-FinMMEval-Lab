"""Prompts and answer parsing for the three reasoners.

direct : the baseline/training prompt; the answer letter is scored, nothing is generated
cot    : thinking mode, step-by-step solution, final line "Answer: X"
pot    : program of thought - the model writes a Python program, we execute it, it prints "ANSWER: X"

Instructions are in English for every language (the question and options stay in their language).
"""

from __future__ import annotations

import re

from data import options_block

LANG_NAMES = {"english": "English", "chinese": "Chinese", "arabic": "Arabic", "hindi": "Hindi",
              "slovak": "Slovak", "spanish": "Spanish", "greek": "Greek"}

COT_TEMPLATE = """The following multiple-choice question comes from a professional finance or accounting exam. \
The question is in {lang}.

Solve it step by step: identify the concept, rule or formula that applies, carry out every calculation \
carefully, and check each option before deciding. Exactly one option is correct.
End your reply with a final line of the form "Answer: X", where X is the letter of the correct option.

Question:
{question}

Options:
{options}"""

POT_TEMPLATE = """The following multiple-choice question comes from a professional finance or accounting exam. \
The question is in {lang}.

Write a short Python 3 program that solves it:
- put the numbers given in the question into well-named variables,
- compute the result step by step (use only the Python standard library),
- compare the result with the options and select the one that matches best,
- if no calculation is needed, write the reasoning as comments and still select an option.
The program must print exactly one final line: ANSWER: X   (X = the letter of the selected option)

Question:
{question}

Options:
{options}

Reply with the program in a single ```python code block."""

THINK_END = "</think>"
ANSWER_RE = re.compile(r"(?:Answer|ANSWER|answer)\s*(?:is)?\s*[:：]?\s*\**\s*\(?([A-J])\)?(?![A-Za-z])")
BOXED_RE = re.compile(r"\\boxed\{\s*\(?([A-J])\)?\s*\}")
CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
PROGRAM_ANSWER_RE = re.compile(r"ANSWER\s*[:：]\s*\(?([A-J])\)?")


def cot_prompt(row: dict) -> str:
    return COT_TEMPLATE.format(lang=LANG_NAMES.get(row["language"], row["language"]), question=row["question"],
                               options=options_block(row["options"]))


def pot_prompt(row: dict) -> str:
    return POT_TEMPLATE.format(lang=LANG_NAMES.get(row["language"], row["language"]), question=row["question"],
                               options=options_block(row["options"]))


def parse_cot_answer(text: str, valid: str) -> str | None:
    """Letter from the last 'Answer: X' (or \\boxed{X}) after the thinking block; None if missing."""
    if "<think>" in text and THINK_END not in text:
        return None                                   # thinking was cut off by max_tokens
    final = text.split(THINK_END)[-1]
    for regex in (ANSWER_RE, BOXED_RE):
        hits = [m.group(1) for m in regex.finditer(final) if m.group(1) in valid]
        if hits:
            return hits[-1]
    return None


def extract_code(text: str) -> str | None:
    blocks = CODE_RE.findall(text.split(THINK_END)[-1])
    return blocks[-1] if blocks else None


def parse_program_output(stdout: str, valid: str) -> str | None:
    hits = [m.group(1) for m in PROGRAM_ANSWER_RE.finditer(stdout) if m.group(1) in valid]
    return hits[-1] if hits else None
