"""Step-by-step (chain-of-thought) prompts, answer parsing, option rotations and the vLLM back-end.

Every Task 1 prompt is "<instruction>\n\nQuestion:\n...\n\nOptions:\nA. ...\n\nAnswer:" (train, dev gold, silver
test, Slovak NBS). The CoT prompt keeps the question and options as they are and replaces the instruction
("return only the letter") with one asking for a step-by-step solution that ends with "Answer: X". The teacher
and the student see the same CoT prompt; the teacher is also asked to keep the solution short.
"""
import random
import re

from options import LETTERS, build_prompt, reorderable

COT_INSTRUCTION = (
    "Solve the following multiple-choice question from a finance or accounting exam step by step: identify the "
    "concept, rule or formula that applies, carry out every calculation, and check the options before deciding. "
    "Exactly one option is correct. End with a final line of the form \"Answer: X\", where X is the letter of the "
    "correct option.")
TEACHER_NOTE = "Write the solution in English and keep it concise (at most about 250 words)."
HINT = ("The correct option is {letter}. Write a solution that reaches it by reasoning, as if you had solved the "
        "question yourself; do not mention that the answer was given.")

_ANSWER = re.compile(r"(?:Answer|ANSWER|answer)\s*(?:is)?\s*[:：]?\s*\**\s*\(?([A-F])\)?(?![A-Za-z])")


def cot_prompt(prompt):
    """The CoT version of a Task 1 prompt (same question and options, new instruction, no trailing 'Answer:')."""
    head, sep, rest = prompt.partition("\n\nQuestion:")
    assert sep and rest.endswith("\n\nAnswer:"), "unexpected prompt format"
    return COT_INSTRUCTION + sep + rest[:-len("\n\nAnswer:")]


def teacher_prompt(prompt, hint_letter=None):
    text = cot_prompt(prompt) + "\n\n" + TEACHER_NOTE
    return text + "\n" + HINT.format(letter=hint_letter) if hint_letter else text


def strip_think(text):
    """The reply after a <think> block (Qwen3.x may open one even with thinking off); None if it was cut off."""
    if "<think>" in text and "</think>" not in text:
        return None
    return text.split("</think>")[-1].strip()


def parse_answer(text, n):
    """Letter of the last 'Answer: X' with X among the first n letters, or None."""
    text = strip_think(text) or ""
    hits = [m.group(1) for m in _ANSWER.finditer(text) if m.group(1) in LETTERS[:n]]
    return hits[-1] if hits else None


def clean_rationale(text, letter):
    """Training target: the solution up to its last 'Answer:' line, which is rewritten as 'Answer: X'."""
    text = strip_think(text)
    cut = list(_ANSWER.finditer(text))[-1].start()
    return text[:cut].rstrip() + f"\n\nAnswer: {letter}"


def rotations(prompt, n):
    """[(prompt, order)] for every cyclic rotation of the options (order[j] = original index shown at position j).

    Rotation 0 is the original prompt. Questions whose options cannot be reordered get only rotation 0.
    """
    parsed = reorderable(prompt, n)
    if parsed is None:
        return [(prompt, list(range(n)))]
    head, options = parsed
    out = []
    for k in range(n):
        order = [(j + k) % n for j in range(n)]
        out.append((build_prompt(head, [options[o] for o in order]), order))
    return out


class VLLMEngine:
    """vLLM model (optionally with one LoRA adapter applied to every request)."""

    def __init__(self, model, adapter=None, gpu_memory_utilization=0.85, max_model_len=4096, seed=2026,
                 max_num_seqs=128, **kw):
        from vllm import LLM
        self.lora = None
        if adapter:
            import json
            from pathlib import Path
            from vllm.lora.request import LoRARequest
            rank = json.loads((Path(adapter) / "adapter_config.json").read_text())["r"]
            kw.update(enable_lora=True, max_lora_rank=rank)
            self.lora = LoRARequest("adapter", 1, str(adapter))
        args = dict(model=model, gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                    seed=seed, max_num_seqs=max_num_seqs, **kw)
        if any(v in model for v in ("Qwen3.5", "Qwen3.6")):   # vision encoder not needed: language model only
            try:
                self.llm = LLM(language_model_only=True, **args)
            except TypeError:                                  # older vLLM without the option
                self.llm = LLM(limit_mm_per_prompt={"image": 0, "video": 0}, **args)
        else:
            self.llm = LLM(**args)
        self.tok = self.llm.get_tokenizer()
        self.seed = seed

    def chat(self, user_text):
        # enable_thinking=False switches off the <think> block of Qwen3; other templates ignore it
        return self.tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def generate(self, prompts, n=1, temperature=0.0, max_tokens=1024, top_p=1.0, top_k=-1):
        """n completions per prompt: [[{"text", "tokens", "finished"}]]."""
        from vllm import SamplingParams
        params = SamplingParams(n=n, temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens,
                                seed=self.seed)
        outs = self.llm.generate(prompts, params, lora_request=self.lora, use_tqdm=False)
        return [[{"text": o.text, "tokens": len(o.token_ids), "finished": o.finish_reason == "stop"}
                 for o in out.outputs] for out in outs]

    def letter_logprobs(self, prompts, n_choices, with_space=False):
        """Log-probabilities of the option letters as the next token (top 20; a letter outside them gets -50).

        with_space: the letter may also come as a token with a leading space (" A", as after "Answer:");
        each letter then gets the larger of the two log-probabilities.
        """
        from vllm import SamplingParams
        forms = [[l, " " + l] if with_space else [l] for l in LETTERS]
        ids = [[self.tok.encode(f, add_special_tokens=False)[0] for f in fs] for fs in forms]
        params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        outs = self.llm.generate(prompts, params, lora_request=self.lora, use_tqdm=False)
        res = []
        for out, n in zip(outs, n_choices):
            top = out.outputs[0].logprobs[0]
            res.append([max([top[i].logprob for i in ii if i in top], default=-50.0) for ii in ids[:n]])
        return res


class MockEngine:
    """Random but well-formed outputs, to test the pipeline without a GPU."""

    def __init__(self, *_, seed=2026, **__):
        self.rng = random.Random(seed)

    def chat(self, user_text):
        return f"<user>{user_text}<assistant>"

    def generate(self, prompts, n=1, temperature=0.0, max_tokens=1024, **_):
        res = []
        for p in prompts:
            k = max(2, len(re.findall(r"\n[A-F]\. ", p)))
            hinted = re.search(r"The correct option is ([A-F])", p)
            outs = []
            for _ in range(n):
                letter = hinted.group(1) if hinted and self.rng.random() < 0.9 else self.rng.choice(LETTERS[:k])
                r = self.rng.random()
                text = ("Step 1: think.\nStep 2: compute.\n" + (f"Answer: {letter}" if r > 0.1 else "so it is"))
                outs.append({"text": text, "tokens": 12, "finished": r > 0.05})
            res.append(outs)
        return res

    def letter_logprobs(self, prompts, n_choices, with_space=False):
        return [[self.rng.uniform(-5, 0) for _ in range(n)] for n in n_choices]
