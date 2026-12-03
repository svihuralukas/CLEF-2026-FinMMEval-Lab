#!/usr/bin/env python3
"""Self-test of clean_train.py on a small synthetic file with known problems.

Run from task1_training_baselines/:
    python data_cleaning/selftest_clean_train.py

Uses a temporary directory; touches no real data. It only shows that every
rule fires where it should — it says nothing about the real training data.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from common import TEST_FILE, read_jsonl

HERE = Path(__file__).resolve().parent
ZH_HEAD = "请阅读下面的选择题，并只返回正确选项对应的字母。\n\n"
EN_HEAD = "Read the following multiple-choice question and return only the correct option letter.\n\n"


def row(rid, source, language, q, opts, ans, split="train", head=EN_HEAD):
    prompt = f"{head}Question:\n{q}\n\nOptions:\n" + "\n".join(f"{'ABCDEF'[i]}. {t}" for i, t in enumerate(opts)) + "\n\nAnswer:"
    return {"id": rid, "source": source, "language": language, "prompt": prompt, "answer": ans,
            "num_choices": len(opts), "split": split}


AR_HEAD = "اقرأ السؤال التالي واختر الإجابة الصحيحة فقط. أجب بحرف الخيار فقط.\n\n"


def raw(rid, source, language, body, ans, nc, head=EN_HEAD, split="train"):
    """Row with a hand-written (broken) 'Question/Options' body."""
    return {"id": rid, "source": source, "language": language, "prompt": f"{head}Question:\n{body}\n\nAnswer:",
            "answer": ans, "num_choices": nc, "split": split}


def main() -> None:
    test_rows, _ = read_jsonl(TEST_FILE)
    t_en = next(t for t in test_rows if t["language"] == "english")
    t_zh = next(t for t in test_rows if t["language"] == "chinese" and len(t["prompt"]) > 300)
    leak_exact = dict(t_en, id="cfa_cpa_english:leak1", source="cfa_cpa_english", split="train")
    leak_near = dict(t_zh, id="cfa_cpa_chinese:leak2", source="cfa_cpa_chinese", split="train", answer="A",
                     prompt=t_zh["prompt"].replace("Question:\n", "Question:\n请注意：", 1))
    rows = [
        row("bhashabench_en:1", "bhashabench_en", "english", "What is GDP?", ["A measure of output", "A tax", "A bank", "A bond"], "A"),
        row("bhashabench_en:1", "bhashabench_en", "english", "What is GDP?", ["A measure of output", "A tax", "A bank", "A bond"], "A"),   # D1
        row("bhashabench_en:2", "bhashabench_en", "english", "What is inflation?", ["Rising prices", "Falling prices", "Stable prices", "None"], "A"),
        row("bhashabench_en:2", "bhashabench_en", "english", "Define a call option.", ["Right to buy", "Right to sell", "Obligation", "None"], "A"),  # D2
        row("bhashabench_en:3", "bhashabench_en", "english", "What  is  CPI?", ["Price index", "Tax", "Rate", "Fund"], "A"),
        row("bhashabench_en:4", "bhashabench_en", "english", "What is CPI", ["Tax", "Price index", "Rate", "Fund"], "B", split="validation"),  # D3 (shuffled options)
        row("bhashabench_hi:5", "bhashabench_hi", "hindi", "मुद्रास्फीति क्या है?", ["क", "ख", "ग", "घ"], "A"),
        row("bhashabench_hi:6", "bhashabench_hi", "hindi", "मुद्रास्फीति क्या है?", ["क", "ख", "ग", "घ"], "C"),   # D4 conflict
        row("bhashabench_en:7", "bhashabench_en", "english", "Which ratio measures liquidity of a firm in the short run best?",
            ["Current ratio", "Debt ratio", "P/E", "ROE"], "A"),
        row("bhashabench_en:8", "bhashabench_en", "english", "Which ratio measures the liquidity of a firm in the short run best?",
            ["Current ratio", "Debt ratio", "P/E", "ROE"], "A"),                                             # D5 near
        row("bad:1", "bhashabench_en", "english", "Broken answer", ["x", "y"], "D"),                         # F1
        row("flare_es:1", "flare_es", "spanish", "Texto de noticia", ["Finanzas", "Impuestos"], "A"),       # C1
        row("plutus:1", "plutus", "greek", "Κείμενο", ["Α", "Β"], "B"),                                     # C1
        row("cfa_cpa_chinese:1", "cfa_cpa_chinese", "chinese", "下列哪项是流动资产？答案：B", ["存货", "现金", "厂房"], "B", head=ZH_HEAD),   # Z1
        row("cfa_cpa_chinese:2", "cfa_cpa_chinese", "chinese", "以下哪项最准确？ A. 甲方案 B. 乙方案 C. 丙方案",
            ["甲方案", "乙方案", "丙方案"], "A", head=ZH_HEAD),                                                # Z2
        row("cfa_cpa_chinese:3", "cfa_cpa_chinese", "chinese", "公司应选择哪种方法？", ["直线法 B. 双倍余额递减法", "年数总和法"], "A", head=ZH_HEAD),  # Z3
        row("cfa_cpa_chinese:4", "cfa_cpa_chinese", "chinese", "债券价格�如何变化？", ["上升", "下降", "不变"], "B", head=ZH_HEAD),  # Z4
        row("cfa_cpa_chinese:5", "cfa_cpa_chinese", "chinese", "以下哪一项正确？", ["相同", "相同", "不同"], "C", head=ZH_HEAD),  # Z5
        leak_exact, leak_near,                                                                                # L1
        # --- structural repairs ---
        raw("arabic_accounting_train:a1", "arabic_accounting_train", "arabic",                               # A1+R1+R2
            "السؤال: ما هو الأصل؟ المطلوb: اختر\nالخيارات:\na) أ. النقدية\nb) ب. القرض\nc) ج. الإيراد\n\nOptions:\n"
            "B. ب. القرض\nA. أ. النقدية\nC. ج. الإيراد الإجابة:", "A", 3, head=AR_HEAD),
        raw("arabic_accounting_train:a2", "arabic_accounting_train", "arabic",                               # A1 rebuild
            "السؤال: أي القيود صحيح؟\nالخيارات:\na) أ. ح/ النقدية مدينا\nb) ب. ح/ القرض دائنا\nc) ج. كل من (a) و (b) صحيحان\n\n"
            "Options:\nA. و (\nB. صحيحان\nC. ج. كل من (", "C", 3, head=AR_HEAD),
        raw("cfa_cpa_english:g1", "cfa_cpa_english", "english",                                               # G1 (Cyrillic В)
            "Terry preferred stock pays $9 forever at 11%. Value?\n\nOptions:\nA. $81.82. \u0412. $99.00.\nC. $122.22.", "A", 2),
        raw("cfa_cpa_english:q1", "cfa_cpa_english", "english",                                               # Q1
            "Which is the order of claims in liquidation?\nA, Junior, senior secured\nB. Senior unsecured, junior\n"
            "C. Senior secured, junior\n\nOptions:\nB. Senior unsecured, junior\nC. Senior secured, junior", "C", 2),
        raw("bhashabench_en:b1", "bhashabench_en", "english",                                                 # B1
            "Arrange the parts:\nA. is good\nB. Saving\n\nOptions:\n\nOptions:\nA. AB\nB. BA", "B", 2),
        row("bhashabench_en:s1", "bhashabench_en", "english", "Pick the odd one out of the animals listed.",
            ["rabbit", "fish", "dog", "rabbit"], "D"),                                                       # S1
        row("bhashabench_hi:k1", "bhashabench_hi", "hindi", "आर्थिक सर्वेक्षण 2021-22 का केंद्रीय विषय है", ["क", "ख", "ग", "घ"], "A"),
        row("bhashabench_hi:k2", "bhashabench_hi", "hindi", "आर्थिक सर्वेक्षण 2021-22 का केंद्रीय विषय है", ["क", "ख", "ग", "घ"], "B"),  # D4 decided
        row("cfa_cpa_chinese:x1", "cfa_cpa_chinese", "chinese", "Which statement about disclosure is correct?",
            ["披露", "政策", "原则"], "A", head=ZH_HEAD),                                                      # X1
        row("bhashabench_en:dev1", "bhashabench_en", "english",
            "Which budget is regarded as the foundation of the whole master budget of a company?",
            ["Production", "Sales", "Cash", "Capital"], "B"),                                                  # L1 dev
    ]
    dev_rows = [row("en-dev-1", "english_task1_final_public", "english",
                    "Which budget is regarded as the foundation of the whole master budget of a company?",
                    ["Production", "Sales", "Cash", "Capital"], "B", split="dev_gold")]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        train = tmp / "train.jsonl"
        train.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        dev = tmp / "dev.jsonl"
        dev.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8")
        dec = tmp / "decisions.csv"
        dec.write_text("id,decision,reason,evidence\nbhashabench_hi:k2,keep,B is right,test\n"
                       "bhashabench_hi:k1,drop,A is wrong,test\n", encoding="utf-8")
        extra = ["--dev-file", str(dev), "--decisions-file", str(dec)]
        subprocess.run([sys.executable, str(HERE / "clean_train.py"), "--train-file", str(train),
                        "--out-dir", str(tmp / "out"), "--summary-file", str(tmp / "summary.json"), *extra], check=True)
        ann = {(r["id"], r["action"]): r for r in map(json.loads, (tmp / "out" / "public_task1_train_annotated.jsonl").read_text(encoding="utf-8").splitlines())}
        acts = {}
        for (rid, act), r in ann.items():
            acts.setdefault(rid, []).append((act, r["flags"]))
        clean = [json.loads(l) for l in (tmp / "out" / "public_task1_train_clean.jsonl").read_text(encoding="utf-8").splitlines()]
        cid = {r["id"]: r for r in clean}

        checks = {
            "D1 duplicate id+content dropped": any(a.startswith("dropped:D1") for a, _ in acts["bhashabench_en:1"]),
            "D2 duplicate id, other content renamed": "bhashabench_en:2#2" in cid,
            "D3 shuffled duplicate dropped": acts["bhashabench_en:4"][0][0].startswith("dropped:D3"),
            "D4 conflict kept + flagged": "dup_conflict" in cid["bhashabench_hi:5"]["flags"] and "dup_conflict" in cid["bhashabench_hi:6"]["flags"],
            "D5 near duplicate flagged": "near_duplicate" in cid["bhashabench_en:7"]["flags"],
            "F1 invalid answer dropped": acts["bad:1"][0][0].startswith("dropped:F1"),
            "C1 classification flag": cid["flare_es:1"]["is_classification"] and cid["plutus:1"]["is_classification"]
                                       and not cid["bhashabench_en:3"]["is_classification"],
            "Z1 answer key stripped": "答案" not in cid["cfa_cpa_chinese:1"]["prompt"],
            "Z2 repeated options removed": "A. 甲方案 B." not in cid["cfa_cpa_chinese:2"]["prompt"],
            "Z3 glued options flagged": "zh_glued_options_suspected" in cid["cfa_cpa_chinese:3"]["flags"],
            "Z4 garbled flagged": "zh_garbled_text" in cid["cfa_cpa_chinese:4"]["flags"],
            "S2 identical (non-answer) options flagged": "identical_options" in cid["cfa_cpa_chinese:5"]["flags"],
            "L1 exact leak dropped": acts["cfa_cpa_english:leak1"][0][0].startswith("dropped:L1_test_leak_exact"),
            "L1 near leak dropped": acts["cfa_cpa_chinese:leak2"][0][0].startswith("dropped:L1_test_leak_near"),
        }
        P = lambda i: cid[i]["prompt"] if i in cid else ""
        checks.update({
            "A1 block removed, prefixes stripped, R2 sorted, R1 residue gone":
                P("arabic_accounting_train:a1").endswith("Options:\nA. النقدية\nB. القرض\nC. الإيراد\n\nAnswer:")
                and "الخيارات" not in P("arabic_accounting_train:a1"),
            "A1 options rebuilt from block": "C. كل من (a) و (b) صحيحان" in P("arabic_accounting_train:a2"),
            "G1 glued option split + num_choices 3": "\nB. $99.00." in P("cfa_cpa_english:g1")
                and cid["cfa_cpa_english:g1"]["num_choices"] == 3,
            "Q1 option A taken from question": "\nA. Junior, senior secured\nB." in P("cfa_cpa_english:q1")
                and "A, Junior" not in P("cfa_cpa_english:q1"),
            "B1 duplicated Options header removed": "Options:\n\nOptions:" not in P("bhashabench_en:b1")
                and "bhashabench_en:b1" in cid,
            "S1 answer text duplicated -> dropped": acts["bhashabench_en:s1"][0][0].startswith("dropped:S1"),
            "D4 decision applied": acts["bhashabench_hi:k1"][0][0].startswith("dropped:D4_resolved")
                and "dup_conflict_resolved" in cid["bhashabench_hi:k2"]["flags"],
            "X1 script mismatch flagged": "script_mismatch" in cid["cfa_cpa_chinese:x1"]["flags"],
            "L1 dev leak dropped from train": acts["bhashabench_en:dev1"][0][0].startswith("dropped:L1_dev_gold_leak"),
        })
        for name, ok in checks.items():
            print(f"  {'OK  ' if ok else 'FAIL'} {name}")
        if not all(checks.values()):
            raise SystemExit("self-test FAILED")
        # determinism: second run gives identical bytes
        first = (tmp / "out" / "public_task1_train_clean.jsonl").read_bytes()
        subprocess.run([sys.executable, str(HERE / "clean_train.py"), "--train-file", str(train),
                        "--out-dir", str(tmp / "out2"), "--summary-file", str(tmp / "summary2.json"), *extra],
                       check=True, capture_output=True)
        same = first == (tmp / "out2" / "public_task1_train_clean.jsonl").read_bytes()
        print(f"  {'OK  ' if same else 'FAIL'} re-run gives identical output")
        if not same:
            raise SystemExit("self-test FAILED")
    print("self-test passed")


if __name__ == "__main__":
    main()
