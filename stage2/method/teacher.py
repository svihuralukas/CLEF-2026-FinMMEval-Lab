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

Rows are processed in chunks (--chunk); after each chunk the result of every row (solution or none, counters) is
appended to --cache, Slovak rows to --cache-private instead (Slovak texts stay off shared storage). A restarted run
reads both caches and skips the rows already done, so a lost runtime costs at most one chunk.

  python stage2/method/teacher.py --data train_method.jsonl --out train_distill.jsonl --stats-out teacher_stats.json \
      --cache teacher_cache.jsonl --cache-private teacher_cache_sk.jsonl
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
    ap.add_argument("--cache", required=True, help="per-row results, appended after every chunk")
    ap.add_argument("--cache-private", help="cache for Slovak rows (default: --cache)")
    ap.add_argument("--chunk", type=int, default=1000, help="rows per chunk")
    ap.add_argument("--limit", type=int, help="only the first N rows (smoke test)")
    ap.add_argument("--mock", action="store_true", help="random outputs instead of a model (CPU test)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()][:args.limit]
    private = args.cache_private or args.cache
    cache_of = lambda r: private if r["language"] == "slovak" else args.cache
    done = {}
    for path in {args.cache, private}:
        if Path(path).exists():
            for l in open(path, encoding="utf-8"):
                if l.strip():
                    rec = json.loads(l)
                    done[rec["id"]] = rec
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} rows, {len(rows) - len(todo)} already in the cache, {len(todo)} to solve", flush=True)

    t0 = time.time()
    if todo:
        engine = (MockEngine(seed=args.seed) if args.mock else
                  VLLMEngine(args.model, gpu_memory_utilization=args.gpu_memory_utilization,
                             max_model_len=args.max_model_len, seed=args.seed))
    sampling = dict(temperature=args.temperature, top_p=0.8, top_k=20, max_tokens=args.max_tokens)

    def solve(part, hint):
        """{id: (solution or None, Counter)} for the rows of part."""
        prompts = [engine.chat(teacher_prompt(r["prompt"], r["answer"] if hint else None)) for r in part]
        outs = engine.generate(prompts, n=1 if hint else args.samples, **sampling)
        res = {}
        for r, cands in zip(part, outs):
            n, text, stat = int(r["num_choices"]), None, collections.Counter()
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
                elif text is None:
                    text = clean_rationale(c["text"], letter)
            res[r["id"]] = (text, stat)
        return res

    for start in range(0, len(todo), args.chunk):
        part = todo[start:start + args.chunk]
        first = solve(part, hint=False)
        rest = [r for r in part if first[r["id"]][0] is None]
        star = solve(rest, hint=True) if rest else {}
        files = {}
        for r in part:
            text, s1 = first[r["id"]]
            s2 = star[r["id"]][1] if r["id"] in star else collections.Counter()
            how = "sample" if text else None
            if text is None and r["id"] in star and star[r["id"]][0]:
                text, how = star[r["id"]][0], "star"
            rec = {"id": r["id"], "teacher": how, "answer": text, "pass_samples": dict(s1), "pass_star": dict(s2)}
            done[r["id"]] = rec
            files.setdefault(cache_of(r), []).append(json.dumps(rec, ensure_ascii=False) + "\n")
        for path, lines in files.items():
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.writelines(lines)
        print(f"{start + len(part)}/{len(todo)} rows ({time.time() - t0:.0f}s)", flush=True)

    per_lang = collections.defaultdict(collections.Counter)
    pass1, pass2, kept = collections.Counter(), collections.Counter(), collections.Counter()
    tmp = Path(args.out + ".tmp")          # renamed at the end: a cut-off run leaves no partial output
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            rec = done[r["id"]]
            key = (r["language"], r["split"])
            per_lang[key]["rows"] += 1
            pass1.update(rec["pass_samples"])
            pass2.update(rec["pass_star"])
            how = rec["teacher"]
            per_lang[key][how or "dropped"] += 1
            kept[how or "dropped"] += 1
            if how:
                out = dict(r, prompt=cot_prompt(r["prompt"]), answer=rec["answer"], letter=r["answer"], teacher=how)
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
    tmp.replace(args.out)

    stats = {"model": args.model, "samples": args.samples, "temperature": args.temperature,
             "max_tokens": args.max_tokens, "seed": args.seed, "rows": len(rows),
             "kept_sample": kept["sample"], "kept_star": kept["star"], "dropped": kept["dropped"],
             "pass_samples": dict(pass1), "pass_star": dict(pass2),
             "by_language_split": {f"{l}/{s}": dict(c) for (l, s), c in sorted(per_lang.items())},
             "minutes_this_run": round((time.time() - t0) / 60, 1), "rows_this_run": len(todo)}
    Path(args.stats_out).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("rows", "kept_sample", "kept_star", "dropped", "minutes_this_run")}))


if __name__ == "__main__":
    main()
