#!/usr/bin/env python
"""Evaluate a model (optionally + LoRA adapter) with vLLM, once without and once with option rotations.

--mode cot      the model writes a step-by-step solution (CoT prompt from cot.py, greedy) and its last
                "Answer: X" is read. If there is none (cut off or missing), "\\n\\nAnswer:" is appended to the
                solution and the most likely option letter is taken (letter-logit fallback, counted).
                std = rotation 0 (original order); deb = majority vote over all cyclic rotations of the options,
                each answer mapped back to its option; a tie is broken by the rotation-0 answer, then by option order.
--mode letters  the stage-1 prompt, answer = most likely option letter (as evaluate_models.py).
                std = rotation 0; deb = option log-probabilities averaged over the rotations (PriDe-style, as
                eval_debias.py).
Questions whose options refer to each other ("all of the above") have only rotation 0.

Writes <out-std>/eval_<name>.json and <out-deb>/eval_<name>.json in the evaluate_models.py format, and with
--texts-out the generated solutions (jsonl; may contain question text, keep it off the public repo).

  python stage2/method/vllm_eval.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter M/final_adapter --mode cot \
      --data dev_gold.jsonl --out-std eval/dev_gold/M --out-deb eval/dev_gold/M_vote
"""
import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cot import MockEngine, VLLMEngine, cot_prompt, parse_answer, rotations  # noqa: E402
from options import LETTERS  # noqa: E402


def summarize(preds):
    stat = collections.defaultdict(lambda: [0, 0])
    for p in preds:
        for k in ("ALL", p["language"], p["source"]):
            stat[k][0] += int(p["ok"])
            stat[k][1] += 1
    return {k: {"acc": round(c / n, 4), "correct": c, "n": n} for k, (c, n) in sorted(stat.items())}


def vote(answers):
    """answers: original option index per rotation (rotation 0 first). Majority; tie -> rotation 0, then lowest."""
    count = collections.Counter(answers)
    best = max(count.values())
    tied = [o for o, c in count.items() if c == best]
    return answers[0] if answers[0] in tied else min(tied)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--mode", choices=["cot", "letters"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-std", required=True)
    ap.add_argument("--out-deb", required=True)
    ap.add_argument("--name", default="qwen_lora", help="file name eval_<name>.json")
    ap.add_argument("--texts-out")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()][:args.limit]
    engine = (MockEngine() if args.mock else
              VLLMEngine(args.model, args.adapter, gpu_memory_utilization=args.gpu_memory_utilization,
                         max_model_len=args.max_model_len))
    t0 = time.time()

    items = []                       # (row index, order, prompt) for every rotation of every question
    for i, r in enumerate(rows):
        n = int(r["num_choices"])
        for prompt, order in rotations(r["prompt"], n):
            text = cot_prompt(prompt) if args.mode == "cot" else prompt
            items.append((i, order, engine.chat(text)))
    print(f"{len(rows)} questions, {len(items)} prompts, mode {args.mode}", flush=True)

    n_of = [int(rows[i]["num_choices"]) for i, _, _ in items]
    answer = [None] * len(items)     # letter at the rotated position
    scores = [None] * len(items)     # letters mode: log-probabilities of the letters
    texts = [None] * len(items)
    forced = 0
    if args.mode == "cot":
        outs = engine.generate([p for _, _, p in items], n=1, temperature=0.0, max_tokens=args.max_tokens)
        missing = []
        for k, out in enumerate(outs):
            texts[k] = out[0]["text"]
            answer[k] = parse_answer(texts[k], n_of[k]) if out[0]["finished"] else None
            if answer[k] is None:
                missing.append(k)
        if missing:                  # fallback: read the letter after an appended "Answer:"
            lp = engine.letter_logprobs([items[k][2] + texts[k].rstrip() + "\n\nAnswer:" for k in missing],
                                        [n_of[k] for k in missing], with_space=True)   # after "Answer:" comes " X"
            for k, s in zip(missing, lp):
                answer[k] = LETTERS[max(range(len(s)), key=s.__getitem__)]
            forced = len(missing)
    else:
        lp = engine.letter_logprobs([p for _, _, p in items], n_of)
        for k, s in enumerate(lp):
            z = math.log(sum(math.exp(x) for x in s))
            scores[k] = [x - z for x in s]           # renormalised over the option letters
            answer[k] = LETTERS[max(range(len(s)), key=s.__getitem__)]
    print(f"generated in {time.time() - t0:.0f}s, letter fallback for {forced} of {len(items)}", flush=True)

    by_q = collections.defaultdict(list)
    for k, (i, order, _) in enumerate(items):
        by_q[i].append(k)
    std, deb, text_rows = [], [], []
    for i, r in enumerate(rows):
        n, gold = int(r["num_choices"]), r["answer"].strip().upper()[:1]
        base = {"id": r["id"], "language": r["language"], "source": r["source"], "gold": gold}
        ks = by_q[i]
        mapped = [items[k][1][LETTERS.index(answer[k])] for k in ks]     # original option index per rotation
        p_std = LETTERS[mapped[0]]
        if args.mode == "cot":
            p_deb = LETTERS[vote(mapped)]
        else:
            total = [0.0] * n
            for k in ks:
                for j, orig in enumerate(items[k][1]):
                    total[orig] += scores[k][j]
            p_deb = LETTERS[max(range(n), key=total.__getitem__)]
        std.append({**base, "pred": p_std, "ok": p_std == gold})
        deb.append({**base, "pred": p_deb, "ok": p_deb == gold, "rotations": len(ks),
                    "votes": "".join(LETTERS[m] for m in mapped)})
        if args.mode == "cot":
            text_rows.append({"id": r["id"], "votes": "".join(LETTERS[m] for m in mapped),
                              "texts": [texts[k] for k in ks]})

    for out, preds in ((args.out_std, std), (args.out_deb, deb)):
        Path(out).mkdir(parents=True, exist_ok=True)
        path = Path(out) / f"eval_{args.name}.json"
        summary = summarize(preds)
        meta = {"model": args.model, "adapter": args.adapter, "mode": args.mode, "data": str(args.data),
                "prompts": len(items), "letter_fallback": forced, "seconds": round(time.time() - t0)}
        path.write_text(json.dumps({"summary": summary, "meta": meta, "preds": preds}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"Saved: {path}  ALL acc = {summary['ALL']['acc']}")
    if args.texts_out and text_rows:
        with open(args.texts_out, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in text_rows)


if __name__ == "__main__":
    main()
