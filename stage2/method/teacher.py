#!/usr/bin/env python
"""Teacher: a large open model writes step-by-step solutions of the training questions (distillation data).

Input is the method training file from build_train.py (options already shuffled, Chinese questions twice, each
copy in its own order). For every row (train and validation):
  1. the teacher gets the CoT prompt (cot.py) and writes --samples solutions (temperature 0.7);
     the first solution that ends with the correct letter is kept (rejection sampling);
  2. if none does, the teacher gets one more try with the correct letter given as a hint (STaR rationalisation,
     Zelikman et al. 2022); a correct solution is kept and flagged "star";
  3. otherwise the row is dropped (counted in the statistics).
Output rows keep the fields of the input; "prompt" becomes the CoT prompt, "answer" the solution ending with
"Answer: X", plus "letter" (the correct letter) and "teacher" ("sample" or "star").
The teacher only uses the training answers; dev and test sets are never seen here.

  python stage2/method/teacher.py --data train_method.jsonl --out train_distill.jsonl --stats-out teacher_stats.json
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cot import MockEngine, VLLMEngine, clean_rationale, cot_prompt, parse_answer, teacher_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.6-27B-FP8")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, help="only the first N rows (smoke test)")
    ap.add_argument("--mock", action="store_true", help="random outputs instead of a model (CPU test)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()][:args.limit]
    engine = (MockEngine(seed=args.seed) if args.mock else
              VLLMEngine(args.model, gpu_memory_utilization=args.gpu_memory_utilization,
                         max_model_len=args.max_model_len, seed=args.seed))
    sampling = dict(temperature=args.temperature, top_p=0.8, top_k=20, max_tokens=args.max_tokens)
    t0 = time.time()

    def solve(todo, hint):
        prompts = [engine.chat(teacher_prompt(r["prompt"], r["answer"] if hint else None)) for r in todo]
        outs = engine.generate(prompts, n=1 if hint else args.samples, **sampling)
        found, stat = {}, collections.Counter()
        for r, cands in zip(todo, outs):
            n = int(r["num_choices"])
            for c in cands:
                stat["generated"] += 1
                stat["tokens"] += c["tokens"]
                if not c["finished"]:
                    stat["cut_by_max_tokens"] += 1
                    continue
                letter = parse_answer(c["text"], n)
                if letter is None:
                    stat["no_answer"] += 1
                elif letter != r["answer"]:
                    stat["wrong"] += 1
                elif r["id"] not in found:
                    found[r["id"]] = clean_rationale(c["text"], letter)
        return found, stat

    found, stat1 = solve(rows, hint=False)
    print(f"samples: {len(found)}/{len(rows)} solved ({time.time() - t0:.0f}s)", flush=True)
    rest = [r for r in rows if r["id"] not in found]
    star, stat2 = solve(rest, hint=True) if rest else ({}, collections.Counter())
    print(f"STaR: {len(star)}/{len(rest)} solved ({time.time() - t0:.0f}s)", flush=True)

    per_lang = collections.defaultdict(collections.Counter)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            key = (r["language"], r["split"])
            per_lang[key]["rows"] += 1
            if r["id"] in found:
                text, how = found[r["id"]], "sample"
            elif r["id"] in star:
                text, how = star[r["id"]], "star"
            else:
                per_lang[key]["dropped"] += 1
                continue
            per_lang[key][how] += 1
            out = dict(r, prompt=cot_prompt(r["prompt"]), answer=text, letter=r["answer"], teacher=how)
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    stats = {"model": args.model, "samples": args.samples, "temperature": args.temperature,
             "max_tokens": args.max_tokens, "seed": args.seed, "rows": len(rows),
             "kept_sample": len(found), "kept_star": len(star), "dropped": len(rows) - len(found) - len(star),
             "pass_samples": dict(stat1), "pass_star": dict(stat2),
             "by_language_split": {f"{l}/{s}": dict(c) for (l, s), c in sorted(per_lang.items())},
             "minutes": round((time.time() - t0) / 60, 1)}
    Path(args.stats_out).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("rows", "kept_sample", "kept_star", "dropped", "minutes")}))


if __name__ == "__main__":
    main()
