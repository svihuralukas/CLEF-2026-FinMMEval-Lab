#!/usr/bin/env python3
"""Run the whole cleaning pipeline in the right order.

Run from task1_training_baselines/:
    python data_cleaning/run_all.py

1. build_dev_gold.py           golden dev set -> gold/dev_gold.jsonl   (skipped if gold/dev_gold/ is missing)
   silver_dev_eval.py pairs     EN-ZH pairs in the dev set -> reports/dev_en_zh_pairs.csv
2. check_test_set.py           test set: format, duplicates, EN-ZH pairs, LLM caches, agreement groups
3. selftest_clean_train.py     synthetic self-test of all training-data rules
4. clean_train.py              training data: repairs, drops, flags, leakage vs test + dev
5. verify_against_source.py    repaired rows vs source parquet files (skipped if cache/public_sources/ is missing)
6. build_report.py             reports/data_cleaning_report.md
"""

import subprocess
import sys
from pathlib import Path

from common import DEV_SRC_DIR, SOURCE_CACHE_DIR, TRAIN_FILE

HERE = Path(__file__).resolve().parent


def run(script: str, *args: str) -> None:
    print(f"\n=== {script} {' '.join(args)}")
    subprocess.run([sys.executable, str(HERE / script), *args], check=True, cwd=HERE.parent)


if __name__ == "__main__":
    if DEV_SRC_DIR.exists():
        run("build_dev_gold.py")
        run("silver_dev_eval.py", "pairs")          # EN-ZH translation pairs in the dev set (needed for silver rule)
    else:
        print(f"\n=== build_dev_gold.py SKIPPED: {DEV_SRC_DIR} not found (dev questions + gold answers)")
    run("check_test_set.py")
    run("selftest_clean_train.py")
    if TRAIN_FILE.exists():
        run("clean_train.py")
        if SOURCE_CACHE_DIR.exists():
            run("verify_against_source.py")
        else:
            print(f"\n=== verify_against_source.py SKIPPED: {SOURCE_CACHE_DIR} not found")
    else:
        print(f"\n=== clean_train.py SKIPPED: {TRAIN_FILE} not found.\n"
              "    Generate it with:  python prepare_public_task1_data.py   (needs HF token)")
    run("build_report.py")
