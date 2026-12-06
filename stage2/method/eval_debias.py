#!/usr/bin/env python
"""Evaluate a LoRA adapter twice in one pass: the stage-1 way and with option-order debiasing.

Standard (as evaluate_models.py): one prompt, prediction = argmax over the option-letter logits.
Debiased (cyclic permutation averaging, the idea of PriDe, Zheng et al., ICLR 2024): the question is scored
with its options rotated n times (A B C D, B C D A, ...); the log-probabilities of each option *text* are
averaged over the rotations and the best option wins. A position the model prefers is then shared by all
options equally. Questions whose options refer to each other ("all of the above") keep the standard answer.

Rotation 0 is the original prompt, so the standard result comes from the same forward pass and is
identical to evaluate_models.py (same model loading, chat template, dtype and letter tokens, which are
imported from it).

  python stage2/method/eval_debias.py --stage1-dir task1_training_baselines --model qwen \
      --adapter <dir>/final_adapter --data dev_gold.jsonl --out-std out/E1 --out-deb out/E1_deb
Writes <out>/eval_<model>_lora.json in the evaluate_models.py format (summary + preds).
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from options import build_prompt, reorderable  # noqa: E402


def summarize(preds):
    stat = collections.defaultdict(lambda: [0, 0])
    for p in preds:
        for k in ("ALL", p["language"], p["source"]):
            stat[k][0] += int(p["ok"])
            stat[k][1] += 1
    return {k: {"acc": round(c / n, 4), "correct": c, "n": n} for k, (c, n) in sorted(stat.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage1-dir", required=True, help="task1_training_baselines (evaluate_models.py is imported)")
    ap.add_argument("--model", choices=["qwen", "ministral"], required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-std", required=True)
    ap.add_argument("--out-deb", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.stage1_dir).resolve()))
    import evaluate_models as em
    from peft import PeftModel
    from transformers import AutoTokenizer

    rows = em.load_rows(args.data, split=None)
    device = em.resolve_device("auto")
    dtype = em.pick_dtype(device, "auto")
    tok = AutoTokenizer.from_pretrained(em.MODELS[args.model]["base"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in em.LETTERS]
    adapter = em.resolve_adapter(args.adapter)
    assert adapter is not None, f"adapter not found: {args.adapter}"

    print(f"model={args.model} adapter={adapter} data={args.data} n={len(rows)} dtype={dtype}")
    model = em.load_base_model(args.model, dtype, device)
    model = PeftModel.from_pretrained(model, str(adapter))
    model = model.to(next(model.parameters()).dtype)
    model.eval()

    @torch.no_grad()
    def letter_logprobs(prompt, n):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        x = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        logits = model(**x).logits[0, -1]
        sub = logits[letter_ids[:n]]
        return sub, torch.log_softmax(sub.float(), dim=-1)

    std, deb = [], []
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        n = int(r.get("num_choices") or 4)
        gold = r["_gold"]
        base = {"id": r.get("id"), "language": r.get("language"), "source": r.get("source"), "gold": gold}
        raw0, lp0 = letter_logprobs(em.build_prompt_from_row(r), n)
        pred_std = em.LETTERS[int(torch.argmax(raw0))]          # exactly evaluate_models.py
        std.append({**base, "pred": pred_std, "ok": pred_std == gold})

        parsed = reorderable(r["prompt"], n) if r.get("prompt") else None
        if parsed is None:
            deb.append({**base, "pred": pred_std, "ok": pred_std == gold, "rotations": 1})
        else:
            head, options = parsed
            total = lp0.clone()                                   # rotation 0: position j = option j
            for k in range(1, n):
                order = [(j + k) % n for j in range(n)]           # position j shows option order[j]
                _, lp = letter_logprobs(build_prompt(head, [options[o] for o in order]), n)
                for j, orig in enumerate(order):
                    total[orig] += lp[j]
            pred = em.LETTERS[int(torch.argmax(total))]
            deb.append({**base, "pred": pred, "ok": pred == gold, "rotations": n})
        if i % 50 == 0 or i == len(rows):
            acc_s = sum(p["ok"] for p in std) / len(std)
            acc_d = sum(p["ok"] for p in deb) / len(deb)
            print(f"  {i}/{len(rows)}  std {acc_s:.3f}  deb {acc_d:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    for out, preds in ((args.out_std, std), (args.out_deb, deb)):
        Path(out).mkdir(parents=True, exist_ok=True)
        path = Path(out) / f"eval_{args.model}_lora.json"
        path.write_text(json.dumps({"summary": summarize(preds), "preds": preds}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        print(f"Saved: {path}  ALL acc = {summarize(preds)['ALL']['acc']}")


if __name__ == "__main__":
    main()
