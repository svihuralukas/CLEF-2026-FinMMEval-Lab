"""Model back-ends for the reasoners.

VLLMEngine runs an open model (default Qwen3-32B-AWQ) with vLLM on a GPU (Colab).
MockEngine returns random but well-formed outputs, so the whole pipeline can be tested on a CPU.

Both offer the same three operations:
  chat(user_text, thinking)            -> prompt string in the model's chat format
  score(prefixes, continuations)       -> log p(continuation | prefix) for every pair
  generate(prompts, n, ...)            -> n sampled completions per prompt (text, generated tokens, finished)
"""

from __future__ import annotations

import random
import re


class VLLMEngine:
    def __init__(self, model: str, max_model_len: int = 12288, gpu_memory_utilization: float = 0.90,
                 seed: int = 2026, **llm_kwargs):
        from vllm import LLM  # imported here: vLLM is only needed on the GPU machine
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       seed=seed, **llm_kwargs)
        self.tok = self.llm.get_tokenizer()
        self.seed = seed
        self.name = model

    def chat(self, user_text: str, thinking: bool) -> str:
        # Qwen3 chat template: enable_thinking switches the <think> block on or off
        return self.tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=thinking)

    def score(self, prefixes: list[str], continuations: list[str]) -> list[float]:
        """Sum of log-probabilities of the continuation tokens, read from prompt_logprobs."""
        from vllm import SamplingParams
        requests, spans = [], []
        for prefix, cont in zip(prefixes, continuations):
            base = self.tok.encode(prefix, add_special_tokens=False)
            full = self.tok.encode(prefix + cont, add_special_tokens=False)
            k = 0  # common prefix length (tokenisation can merge across the boundary)
            while k < min(len(base), len(full)) and base[k] == full[k]:
                k += 1
            requests.append({"prompt_token_ids": full})
            spans.append((max(k, 1), full))
        params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
        outs = self.llm.generate(requests, params, use_tqdm=True)
        scores = []
        for out, (start, full) in zip(outs, spans):
            plp = out.prompt_logprobs
            scores.append(sum(plp[i][full[i]].logprob for i in range(start, len(full))))
        return scores

    def generate(self, prompts: list[str], n: int, temperature: float, top_p: float, top_k: int,
                 max_tokens: int) -> list[list[dict]]:
        from vllm import SamplingParams
        params = SamplingParams(n=n, temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens,
                                seed=self.seed)
        outs = self.llm.generate(prompts, params, use_tqdm=True)
        return [[{"text": o.text, "tokens": len(o.token_ids), "finished": o.finish_reason == "stop"}
                 for o in out.outputs] for out in outs]


class MockEngine:
    """Random outputs in the right format - for testing the pipeline without a GPU."""

    name = "mock"

    def __init__(self, seed: int = 2026, **_):
        self.rng = random.Random(seed)

    def chat(self, user_text: str, thinking: bool) -> str:
        return f"<user>{user_text}</user><assistant thinking={thinking}>"

    def score(self, prefixes: list[str], continuations: list[str]) -> list[float]:
        return [self.rng.gauss(-1.5, 1.0) for _ in prefixes]

    def generate(self, prompts: list[str], n: int, temperature: float, top_p: float, top_k: int,
                 max_tokens: int) -> list[list[dict]]:
        res = []
        for p in prompts:
            letters = re.findall(r"^([A-J])\. ", p, re.M) or ["A", "B", "C", "D"]
            outs = []
            for _ in range(n):
                letter = self.rng.choice(letters)
                if "```python" in p:  # program-of-thought prompt
                    kind = self.rng.random()
                    if kind < 0.1:
                        text = "```python\nprint(1/0)\n```"                      # runtime error
                    elif kind < 0.2:
                        text = "I think the answer is clear."                     # no code block
                    else:
                        text = f"```python\nx = 100 * 0.05\nprint('ANSWER: {letter}')\n```"
                else:
                    text = f"<think>\nmock reasoning\n</think>\n\nStep 1 ...\nAnswer: {letter}"
                    if self.rng.random() < 0.05:
                        text = "<think>\nthis never ends"                          # truncated thinking
                outs.append({"text": text, "tokens": self.rng.randint(50, 3000), "finished": "Answer" in text
                             or "```" in text})
            res.append(outs)
        return res


def make_engine(kind: str, model: str, **kwargs):
    if kind == "mock":
        return MockEngine(**kwargs)
    return VLLMEngine(model, **kwargs)
