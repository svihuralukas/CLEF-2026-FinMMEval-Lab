#!/usr/bin/env python
"""Combine the stored reasoner outputs into final answers - CPU only, no model needed.

Run from task1_training_baselines/:
  python cascade/fuse.py --run-dir results/cascade/dev_gold --data dev_gold
  # cascade threshold chosen on the silver test, applied to dev gold (no tuning on the reported set):
  python cascade/fuse.py --run-dir results/cascade/dev_gold --data dev_gold \\
      --select-on results/cascade/test --select-data test

Strategies (one eval_<name>.json each, same format as evaluate_models.py -> compare_runs.py works):
  direct          letter scores, original option order
  direct_perm     letter scores averaged over all cyclic shifts of the options (permutation debiasing)
  cot1            one thinking-mode solution
  cot_sc          majority vote of k thinking-mode solutions (self-consistency)
  pot_sc          majority vote of k executed programs
  ensemble        mean of three distributions: direct_perm probabilities, cot vote shares and
                  (calc questions only) pot vote shares
  ens_no_pot / ens_no_direct / ens_no_cot / ens_pot_all / ens_no_debias   ablations of the ensemble
  cascade         direct_perm if its top probability >= tau, otherwise ensemble
  direct_perm_prior  (analysis, only with --select-on) direct_perm multiplied by the share of each gold
                  letter per language and number of options, counted on the --select-on set; shows how
                  much of the score comes from an uneven answer-letter distribution
  oracle          correct if any reasoner's answer is correct (upper bound, not a real system)

Ties are broken by the direct_perm probability; a reasoner without any valid vote is left out.

<out-dir>/predictions.jsonl holds the final answer for EVERY question, also those without a gold answer
(new questions): cascade when cot or pot outputs exist, otherwise direct_perm. For new questions give
the tau chosen on dev gold with --tau.
Cost = generated tokens per question (direct scoring generates none).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

TAUS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 1.01]   # 1.01 = always escalate
# reasoners (besides direct) a strategy cannot do without; strategies whose needs are missing are not reported
NEEDS = {"cot1": {"cot"}, "cot_sc": {"cot"}, "pot_sc": {"pot"}, "ens_no_pot": {"cot"}, "ens_no_cot": {"pot"},
         "ens_pot_all": {"cot", "pot"}}


def read(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def vote_dist(votes, n):
    valid = [v for v in votes if v]
    if not valid:
        return None
    c = Counter(valid)
    return [c.get(D.dc.LETTERS[i], 0) / len(valid) for i in range(n)]


def argmax(dist, tie_break):
    best = max(dist)
    cands = [i for i, p in enumerate(dist) if p >= best - 1e-12]
    return max(cands, key=lambda i: tie_break[i]) if len(cands) > 1 else cands[0]


def mean_dists(dists):
    dists = [d for d in dists if d is not None]
    return [sum(col) / len(dists) for col in zip(*dists)] if dists else None


def load_run(run_dir: Path, data_name: str):
    rows = D.load(data_name)
    direct, cot, pot = (read(run_dir / f"{n}.jsonl") for n in ("direct", "cot", "pot"))
    if not direct:
        raise SystemExit(f"{run_dir}/direct.jsonl is missing - direct scores are needed for every strategy")
    missing = [r["id"] for r in rows if r["id"] not in direct]
    if missing:
        print(f"Warning: {len(missing)} questions without direct scores are skipped (e.g. {missing[:3]})")
    rows = [r for r in rows if r["id"] in direct]
    return rows, direct, cot, pot


def letter_prior(rows):
    """(language, number of options) -> share of each gold letter, add-one smoothed."""
    counts = defaultdict(Counter)
    for r in rows:
        if r["gold"]:
            counts[(r["language"], len(r["options"]))][r["gold"]] += 1
    return {k: [(c[D.dc.LETTERS[i]] + 1) / (sum(c.values()) + k[1]) for i in range(k[1])] for k, c in counts.items()}


def decide(rows, direct, cot, pot, prior=None):
    """Per question: answer index and cost of every base strategy + the ensemble ingredients."""
    out = {}
    for r in rows:
        i, n = r["id"], len(r["options"])
        probs = direct[i]["probs"]
        p0, pperm = probs[0], mean_dists(probs)
        c, p = cot.get(i), pot.get(i)
        dc_ = vote_dist(c["votes"], n) if c else None
        dp_ = vote_dist(p["votes"], n) if p else None
        c_cost = sum(c["tokens"]) if c else 0
        p_cost = sum(p["tokens"]) if p else 0
        calc = r["qtype"] == "calc"
        dec = {
            "direct": (argmax(p0, p0), 0),
            "direct_perm": (argmax(pperm, pperm), 0),
            **({"direct_perm_prior": (argmax([a * b for a, b in zip(
                pperm, prior.get((r["language"], n), [1] * n))], pperm), 0)} if prior is not None else {}),
            "cot1": ((D.dc.LETTERS.index(c["votes"][0]) if c and c["votes"][0] else argmax(pperm, pperm)),
                     c["tokens"][0] if c else 0),
            "cot_sc": (argmax(dc_, pperm) if dc_ else argmax(pperm, pperm), c_cost),
            "pot_sc": (argmax(dp_, pperm) if dp_ else argmax(pperm, pperm), p_cost),
        }
        ens = {
            "ensemble": ([pperm, dc_, dp_ if calc else None], c_cost + (p_cost if calc else 0)),
            "ens_no_pot": ([pperm, dc_], c_cost),
            "ens_no_direct": ([dc_, dp_ if calc else None], c_cost + (p_cost if calc else 0)),
            "ens_no_cot": ([pperm, dp_ if calc else None], p_cost if calc else 0),
            "ens_pot_all": ([pperm, dc_, dp_], c_cost + p_cost),
            "ens_no_debias": ([p0, dc_, dp_ if calc else None], c_cost + (p_cost if calc else 0)),
        }
        for name, (dists, cost) in ens.items():
            dec[name] = (argmax(mean_dists(dists) or pperm, pperm), cost)
        out[i] = {"dec": dec, "conf": max(pperm),
                  "any_correct": None if r["gold"] is None else any(
                      D.dc.LETTERS[a] == r["gold"] for name, (a, _) in dec.items() if name != "direct_perm_prior")
                  or any(v == r["gold"] for v in (c["votes"] if c else []) + (p["votes"] if p else []))}
    return out


def cascade(rows, per_q, tau):
    res = {}
    for r in rows:
        q = per_q[r["id"]]
        res[r["id"]] = q["dec"]["direct_perm"] if q["conf"] >= tau else q["dec"]["ensemble"]
    return res


def accuracy(rows, answers):
    ok = [D.dc.LETTERS[answers[r["id"]][0]] == r["gold"] for r in rows if r["gold"]]
    return sum(ok) / len(ok) if ok else float("nan")


def select_tau(select_dir, select_data):
    """tau with the best cascade accuracy on another set, and that set's gold-letter prior."""
    rows, *parts = load_run(Path(select_dir), select_data)
    per_q = decide(rows, *parts)
    scored = [(accuracy(rows, cascade(rows, per_q, t)), -t) for t in TAUS]
    acc, neg_t = max(scored)                       # best accuracy, ties -> lower tau (cheaper)
    print(f"tau selected on {select_dir}: {-neg_t} (accuracy there {acc:.4f})")
    return -neg_t, letter_prior(D.load(select_data))


def summarise(rows, answers):
    groups = defaultdict(list)
    for r in rows:
        ok = D.dc.LETTERS[answers[r["id"]][0]] == r["gold"]
        for g in ("ALL", r["language"], f"type:{r['qtype']}"):
            groups[g].append((ok, answers[r["id"]][1]))
    return {g: {"acc": round(sum(o for o, _ in v) / len(v), 4), "correct": sum(o for o, _ in v), "n": len(v),
                "avg_gen_tokens": round(sum(c for _, c in v) / len(v), 1)} for g, v in sorted(groups.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data", default="dev_gold")
    ap.add_argument("--out-dir", help="default: <run-dir>/fused")
    ap.add_argument("--tau", type=float, default=0.9, help="cascade threshold if --select-on is not given")
    ap.add_argument("--select-on", help="run dir of ANOTHER set on which tau is chosen")
    ap.add_argument("--select-data", default="test")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "fused"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows, direct, cot, pot = load_run(run_dir, args.data)
    rows = [r for r in all_rows if r["gold"]]
    print(f"questions: {len(all_rows)}, with gold: {len(rows)}  | cot: {len(cot)}  pot: {len(pot)}")

    tau, prior = select_tau(args.select_on, args.select_data) if args.select_on else (args.tau, None)
    have = {n for n, d in (("cot", cot), ("pot", pot)) if d}

    all_q = decide(all_rows, direct, cot, pot)
    final = cascade(all_rows, all_q, tau) if have else {i: q["dec"]["direct_perm"] for i, q in all_q.items()}
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps({"id": r["id"], "language": r["language"], "answer": D.dc.LETTERS[final[r["id"]][0]],
                                "confidence": round(all_q[r["id"]]["conf"], 4),
                                "escalated": bool(have) and all_q[r["id"]]["conf"] < tau}, ensure_ascii=False) + "\n")
    print(f"predictions ({'cascade, tau = ' + str(tau) if have else 'direct_perm'}): {out_dir / 'predictions.jsonl'}")
    if not rows:
        return

    per_q = decide(rows, direct, cot, pot, prior)
    names = [n for n in next(iter(per_q.values()))["dec"]
             if NEEDS.get(n, set()) <= have and (have or n in ("direct", "direct_perm", "direct_perm_prior"))]
    strategies = {name: {r["id"]: per_q[r["id"]]["dec"][name] for r in rows} for name in names}
    if have:
        strategies["cascade"] = cascade(rows, per_q, tau)

    summary = {"tau": tau, "strategies": {}, "cascade_curve": [], "oracle": None, "diagnostics": {}}
    for name, answers in strategies.items():
        s = summarise(rows, answers)
        summary["strategies"][name] = s
        preds = []
        for r in rows:
            a, cost = answers[r["id"]]
            pred = D.dc.LETTERS[a]
            preds.append({"id": r["id"], "language": r["language"], "qtype": r["qtype"],
                          **({"agreement_group": r["agreement_group"]} if "agreement_group" in r else {}),
                          "pred": pred, "gold": r["gold"], "ok": pred == r["gold"], "gen_tokens": cost})
        with open(out_dir / f"eval_{name}.json", "w", encoding="utf-8") as f:
            json.dump({"summary": s, "preds": preds}, f, ensure_ascii=False, indent=1)

    for t in TAUS if have else []:
        ans = cascade(rows, per_q, t)
        esc = sum(per_q[r["id"]]["conf"] < t for r in rows) / len(rows)
        s = summarise(rows, ans)["ALL"]
        summary["cascade_curve"].append({"tau": t, "escalated": round(esc, 4), "acc": s["acc"],
                                         "avg_gen_tokens": s["avg_gen_tokens"]})
    summary["oracle"] = round(sum(per_q[r["id"]]["any_correct"] for r in rows) / len(rows), 4)
    if cot:
        votes = [v for c in cot.values() for v in c["votes"]]
        summary["diagnostics"]["cot_no_answer_rate"] = round(sum(v is None for v in votes) / len(votes), 4)
        summary["diagnostics"]["cot_avg_tokens_per_sample"] = round(
            sum(t for c in cot.values() for t in c["tokens"]) / len(votes), 1)
    if pot:
        st = Counter(s for p in pot.values() for s in p["status"])
        summary["diagnostics"]["pot_status"] = dict(st)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    langs = sorted({r["language"] for r in rows})
    cols = ["ALL", *langs, "type:calc", "type:concept"]
    print(f"\n{'strategy':<18}" + "".join(f"{c.replace('type:', ''):>10}" for c in cols) + f"{'gen tok':>10}")
    for name, s in summary["strategies"].items():
        print(f"{name:<18}" + "".join(f"{s[c]['acc']:>10.3f}" if c in s else f"{'-':>10}" for c in cols)
              + f"{s['ALL']['avg_gen_tokens']:>10.0f}")
    print(f"{'oracle':<18}{summary['oracle']:>10.3f}")
    if have:
        print(f"\ncascade (tau = {tau}); curve:")
        for c in summary["cascade_curve"]:
            print(f"  tau {c['tau']:<5} escalated {c['escalated']:.2f}  acc {c['acc']:.3f}  gen tokens {c['avg_gen_tokens']:.0f}")
    print("diagnostics:", summary["diagnostics"])
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
