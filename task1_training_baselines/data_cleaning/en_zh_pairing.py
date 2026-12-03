"""Find which Chinese test questions are translations of English ones.

Method (in this order):
  1. id number  - zh-...-NNN vs en-...-NNN with the same NNN
  2. numbers + structure - multiset of numbers in question+options,
     number of options
  3. lexical bridge - Chinese words are segmented (jieba) and mapped to
     English through the CC-CEDICT dictionary (pycccedict), then compared
     with the English question by TF-IDF cosine similarity.
The three signals are combined into one score; a global one-to-one
assignment (Hungarian algorithm) picks the pairs. Every candidate is then
checked against a manually reviewed decision file
(en_zh_pairs_review.csv). No answer labels are used.
"""

from __future__ import annotations

import logging
import math
import re
import warnings
from collections import Counter

NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
STOP = set("""a an the of to in on and or for is are be by with as at from that this which what its it his her
their not no was were has have had will would can could should may than then into per each any all also such other
these those there they he she we you i if but about more most less least following""".split())


def _stem(w: str) -> str:
    for suf in ("ies", "es", "s", "ing", "ed", "ly"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def en_words(s: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 1]


def numbers(s: str) -> Counter:
    return Counter(x.replace(",", "") for x in NUM_RE.findall(s))


class ZhToEn:
    def __init__(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import jieba
        jieba.setLogLevel(logging.WARNING)
        from pycccedict.cccedict import CcCedict
        self.jieba = jieba
        self.cd = CcCedict()
        self.cache: dict[str, set[str]] = {}

    def _defs(self, tok: str, k: int) -> set[str]:
        e = self.cd.get_entry(tok)
        out: set[str] = set()
        if e:
            for d in e["definitions"][:k]:
                out |= set(en_words(re.sub(r"\(.*?\)|\[.*?\]|CL:.*", "", d)))
        return out

    def words(self, s: str) -> list[str]:
        out: list[str] = []
        for tok in self.jieba.lcut(s):
            if re.fullmatch(r"[A-Za-z]+", tok):
                out += en_words(tok)
                continue
            if not re.search(r"[一-鿿]", tok):
                continue
            if tok not in self.cache:
                ws = self._defs(tok, 4)
                if not ws and len(tok) > 1:
                    for ch in tok:
                        ws |= self._defs(ch, 2)
                self.cache[tok] = ws
            out += sorted(self.cache[tok])
        return out


def pair_scores(en_items: list[dict], zh_items: list[dict]):
    """en_items / zh_items: dicts with id, text (question + options, raw), num_choices.

    Returns (score_matrix, lexical_matrix, number_matrix) as numpy arrays [zh x en].
    number_matrix is -1 where neither side contains numbers.
    """
    import numpy as np

    tr = ZhToEn()
    ew = [Counter(en_words(x["text"])) for x in en_items]
    zw = [Counter(tr.words(x["text"])) for x in zh_items]
    df: Counter = Counter()
    for c in ew:
        df.update(set(c))
    n = len(ew)

    def vec(c: Counter) -> dict:
        v = {w: k * (math.log((n + 1) / (df.get(w, 0) + 1)) + 1) for w, k in c.items()}
        s = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / s for w, x in v.items()}

    ev = [vec(c) for c in ew]
    zv = [vec(c) for c in zw]
    en_n = [numbers(x["text"]) for x in en_items]
    zh_n = [numbers(x["text"]) for x in zh_items]

    S = np.zeros((len(zh_items), len(en_items)))
    L = np.zeros_like(S)
    N = np.full_like(S, -1.0)
    for i in range(len(zh_items)):
        for j in range(len(en_items)):
            lex = sum(x * ev[j].get(w, 0.0) for w, x in zv[i].items())
            a, b = zh_n[i], en_n[j]
            union = sum((a | b).values())
            s = lex
            if union:
                nj = sum((a & b).values()) / union
                N[i, j] = nj
                s = 0.5 * lex + 0.5 * nj
            if zh_items[i]["num_choices"] != en_items[j]["num_choices"]:
                s -= 0.3
            S[i, j] = s
            L[i, j] = lex
    return S, L, N


def assign(S):
    """Global one-to-one assignment maximising the total score."""
    from scipy.optimize import linear_sum_assignment

    rows, cols = linear_sum_assignment(-S)
    return list(zip(rows.tolist(), cols.tolist()))
