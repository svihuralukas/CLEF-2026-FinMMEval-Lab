#!/usr/bin/env python
"""QLoRA fine-tuning of the cascade model for the `direct` reasoner (GPU, e.g. Colab A100).

Run from task1_training_baselines/:
  python cascade/finetune.py --train artifacts/cleaned/public_task1_train_clean.jsonl \
      --train ../slovak_dataset/data/sk_nbs_train.jsonl --output-dir /content/drive/MyDrive/qwen3_32b_lora

Every training example is exactly what the direct reasoner scores (run_reasoners.py): the chat-formatted
baseline prompt with the instruction header in the question's language, thinking switched off, followed
by the answer letter. The adapter therefore changes only the letter scores the cascade reads.

The options of every example are cyclically shifted by a random amount (seeded per id), so the correct
letter is uniformly distributed in training and the adapter cannot learn a letter preference -
the same reason the direct reasoner averages over shifts at test time.

Rows of the classification sources (is_classification, e.g. sentiment labels) are left out: they are not
exam questions. Rows with split == "validation" are used for the evaluation loss; all other rows train.
Training resumes from the last checkpoint in --output-dir (Colab disconnects).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import data as D  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="append", required=True, help="jsonl in project format; repeat for more files")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-32B", help="full-precision weights, loaded in 4 bit (QLoRA)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-length", type=int, default=1024, help="longer examples are left out")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-eval", type=int, default=200, help="validation rows for the evaluation loss")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--no-4bit", action="store_true", help="train in bf16 (needs ~80 GB for a 32B model)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true", help="build and print the examples, no model")
    return ap.parse_args()


def load_rows(paths):
    rows = []
    for p in paths:
        flags = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    flags[r["id"]] = (bool(r.get("is_classification")), r.get("split", "train"))
        for r in D.load(p):
            is_cls, split = flags[r["id"]]
            if not is_cls and r["gold"]:
                rows.append({**r, "split": "validation" if split == "validation" else "train"})
    return rows


def shifted(row, seed):
    """Options cyclically shifted by a random amount; returns (shown options, gold letter after the shift)."""
    n = len(row["options"])
    s = random.Random(f"{seed}:{row['id']}").randrange(n)
    shown = [(D.dc.LETTERS[j], row["options"][(j + s) % n][1]) for j in range(n)]
    gold_i = D.dc.LETTERS.index(row["gold"])
    return shown, D.dc.LETTERS[(gold_i - s) % n]


def chat_prefix(tok, text):
    kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, **kw)


def build_examples(tok, rows, seed, max_len):
    examples, too_long = [], 0
    for r in rows:
        shown, letter = shifted(r, seed)
        prefix = tok.encode(chat_prefix(tok, D.standard_prompt(r, shown)), add_special_tokens=False)
        target = tok.encode(letter + tok.eos_token, add_special_tokens=False)
        ids = prefix + target
        if len(ids) > max_len:
            too_long += 1
            continue
        examples.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                         "labels": [-100] * len(prefix) + target})
    return examples, too_long


def main():
    args = parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = load_rows(args.train)
    train_rows = [r for r in rows if r["split"] == "train"]
    eval_rows = [r for r in rows if r["split"] == "validation"]
    random.Random(args.seed).shuffle(eval_rows)
    eval_rows = eval_rows[: args.max_eval]
    train, long_t = build_examples(tok, train_rows, args.seed, args.max_seq_length)
    evals, _ = build_examples(tok, eval_rows, args.seed, args.max_seq_length)

    langs = {}
    for r in train_rows:
        langs[r["language"]] = langs.get(r["language"], 0) + 1
    letters = {}
    for r in train_rows:
        L = shifted(r, args.seed)[1]
        letters[L] = letters.get(L, 0) + 1
    print(f"train {len(train)} (left out as too long: {long_t})  eval {len(evals)}")
    print("languages:", dict(sorted(langs.items())))
    print("gold letters after shifting:", dict(sorted(letters.items())))
    if args.dry_run:
        print("--- example ---\n" + tok.decode(train[0]["input_ids"]))
        return

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed
    from train_qwen_lora import SupervisedDataCollator   # stage-1 collator: pads input ids and labels

    set_seed(args.seed)
    quant = None if args.no_4bit else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant,
                                                 dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                                                 device_map="auto")
    model.config.use_cache = False
    if quant is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    out = Path(args.output_dir)
    targs = TrainingArguments(
        output_dir=str(out), num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, warmup_steps=0.03, lr_scheduler_type="cosine",
        bf16=torch.cuda.is_available(), use_cpu=not torch.cuda.is_available(), gradient_checkpointing=True, optim="paged_adamw_8bit" if quant is not None else "adamw_torch",
        logging_steps=10, eval_strategy="steps" if evals else "no", eval_steps=100, save_steps=100,
        save_total_limit=2, report_to=[], remove_unused_columns=False, seed=args.seed)
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=evals or None,
                      data_collator=SupervisedDataCollator(tok))
    resume = any(out.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume else None)
    final = out / "final_adapter"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    (final / "training_meta.json").write_text(json.dumps({
        **{k: v for k, v in vars(args).items() if k != "dry_run"}, "train_examples": len(train),
        "eval_examples": len(evals), "languages": langs, "gold_letters": letters,
        "log_history": trainer.state.log_history}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", final)


if __name__ == "__main__":
    main()
