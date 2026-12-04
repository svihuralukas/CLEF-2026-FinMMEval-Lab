#!/usr/bin/env python
"""Run the three reasoners of the cascade over an evaluation set and store their raw outputs.

Run from task1_training_baselines/ (on a GPU machine, e.g. Colab):
  python cascade/run_reasoners.py --data dev_gold --out-dir results/cascade/dev_gold
  python cascade/run_reasoners.py --data test     --out-dir results/cascade/test

  # pipeline test without a GPU (random outputs)
  python cascade/run_reasoners.py --data dev_gold --engine mock --per-language 5 --out-dir results/cascade/mock

Reasoners (--reasoners, default all three):
  direct  scores every option letter with the baseline prompt (no generation), once for every cyclic
          shift of the options -> letter-position bias can be averaged out later (permutation debiasing)
  cot     thinking mode, k sampled step-by-step solutions -> k votes
  pot     k Python programs, each executed -> k votes

Output: <out-dir>/<reasoner>.jsonl (one row per question) + <reasoner>.meta.json (settings).
Every reasoner is run over all questions; how they are combined is decided offline by fuse.py,
so all combinations and ablations come from one GPU run. Finished questions are skipped on a rerun
(resume after a Colab disconnect); use --overwrite to start again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import executor  # noqa: E402
import prompts as P  # noqa: E402
from engines import make_engine  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="dev_gold", help="dev_gold, test, or a path to a jsonl in project format")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reasoners", default="direct,cot,pot")
    ap.add_argument("--engine", choices=["vllm", "hf", "mock"], default="vllm",
                    help="vllm (GPU), hf (transformers, also CPU) or mock (random outputs)")
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--adapter", help="LoRA adapter directory (cascade/finetune.py, or the stage-1 adapter with --engine hf)")
    ap.add_argument("--dtype", default="auto", help="hf engine: float32 / bfloat16 / int8 (CPU, dynamic) / auto")
    ap.add_argument("--threads", type=int, help="hf engine: torch CPU threads")
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--k", type=int, default=5, help="samples per question for cot and pot")
    ap.add_argument("--cot-max-tokens", type=int, default=8192)
    ap.add_argument("--pot-max-tokens", type=int, default=1536)
    ap.add_argument("--no-perms", action="store_true", help="direct: score only the original option order")
    ap.add_argument("--exec-timeout", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=100, help="questions per generate call (results saved after each)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--per-language", type=int)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


# ------------------------------------------------------------------ reasoners
def run_direct(engine, rows, args):
    """For every cyclic shift s, position j shows original option (j + s) mod n.
    Stored: probs[s][i] = probability of ORIGINAL option i under shift s."""
    prefixes, conts, index = [], [], []
    for ri, r in enumerate(rows):
        n = len(r["options"])
        shifts = [0] if args.no_perms else range(n)
        for s in shifts:
            shown = [(D.dc.LETTERS[j], r["options"][(j + s) % n][1]) for j in range(n)]
            prefix = engine.chat(D.standard_prompt(r, shown), thinking=False)
            for j in range(n):
                prefixes.append(prefix)
                conts.append(D.dc.LETTERS[j])
                index.append((ri, s, j))
    scores = engine.score(prefixes, conts)
    raw = {}
    for (ri, s, j), sc in zip(index, scores):
        raw.setdefault(ri, {}).setdefault(s, {})[j] = sc
    out = []
    for ri, r in enumerate(rows):
        n = len(r["options"])
        probs = []
        for s in sorted(raw[ri]):
            p_shown = softmax([raw[ri][s][j] for j in range(n)])
            p_orig = [0.0] * n
            for j in range(n):
                p_orig[(j + s) % n] = p_shown[j]
            probs.append([round(p, 6) for p in p_orig])
        out.append({"id": r["id"], "probs": probs})
    return out


def run_cot(engine, rows, args):
    texts = [engine.chat(P.cot_prompt(r), thinking=True) for r in rows]
    gens = engine.generate(texts, n=args.k, temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.cot_max_tokens)
    out = []
    for r, samples in zip(rows, gens):
        valid = D.dc.LETTERS[: len(r["options"])]
        out.append({"id": r["id"],
                    "votes": [P.parse_cot_answer(s["text"], valid) for s in samples],
                    "tokens": [s["tokens"] for s in samples],
                    "finished": [s["finished"] for s in samples],
                    "texts": [s["text"] for s in samples]})
    return out


def run_pot(engine, rows, args):
    texts = [engine.chat(P.pot_prompt(r), thinking=False) for r in rows]
    gens = engine.generate(texts, n=args.k, temperature=0.7, top_p=0.8, top_k=20, max_tokens=args.pot_max_tokens)
    codes = [P.extract_code(s["text"]) for samples in gens for s in samples]
    results = executor.run_many(codes, timeout=args.exec_timeout)
    out, i = [], 0
    for r, samples in zip(rows, gens):
        valid = D.dc.LETTERS[: len(r["options"])]
        votes, status, stdouts = [], [], []
        for _ in samples:
            code, res = codes[i], results[i]
            i += 1
            if code is None:
                votes.append(None), status.append("no_code"), stdouts.append("")
                continue
            vote = P.parse_program_output(res["stdout"], valid)
            votes.append(vote)
            stdouts.append(res["stdout"][-300:] + ("\n[stderr] " + res["stderr"][-300:] if res["stderr"] else ""))
            status.append("timeout" if res["timeout"] else "error" if res["returncode"] else
                          "ok" if vote else "no_answer")
        out.append({"id": r["id"], "votes": votes, "status": status, "tokens": [s["tokens"] for s in samples],
                    "texts": [s["text"] for s in samples], "stdout": stdouts})
    return out


REASONERS = {"direct": run_direct, "cot": run_cot, "pot": run_pot}


# ------------------------------------------------------------------ main
def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = D.load(args.data, limit=args.limit, per_language=args.per_language)
    data_path = D.DATASETS.get(args.data, Path(args.data))
    print(f"data={data_path}  questions={len(rows)}  engine={args.engine}  model={args.model}")

    engine = make_engine(args.engine, args.model, max_model_len=args.max_model_len,
                         gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
                         adapter=args.adapter, dtype=args.dtype, threads=args.threads)

    for name in [n.strip() for n in args.reasoners.split(",") if n.strip()]:
        path = out_dir / f"{name}.jsonl"
        if args.overwrite and path.exists():
            path.unlink()
        done = set()
        if path.exists():
            with open(path, encoding="utf-8") as f:
                done = {json.loads(l)["id"] for l in f if l.strip()}
        todo = [r for r in rows if r["id"] not in done]
        print(f"\n=== {name}: {len(done)} done, {len(todo)} to go")
        t0 = time.time()
        for start in range(0, len(todo), args.chunk):
            chunk = todo[start:start + args.chunk]
            res = REASONERS[name](engine, chunk, args)
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                for row in res:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  {name}: {start + len(chunk)}/{len(todo)}  ({time.time() - t0:.0f}s)")
        meta = {"reasoner": name, "model": getattr(engine, "name", args.model), "engine": args.engine,
                "data": str(data_path), "data_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
                "questions": len(rows), "k": args.k, "cot_max_tokens": args.cot_max_tokens,
                "pot_max_tokens": args.pot_max_tokens, "perms": not args.no_perms, "seed": args.seed, "adapter": args.adapter,
                "seconds_last_run": round(time.time() - t0, 1)}
        (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nDone. Next: python cascade/fuse.py --run-dir", out_dir)


if __name__ == "__main__":
    main()
