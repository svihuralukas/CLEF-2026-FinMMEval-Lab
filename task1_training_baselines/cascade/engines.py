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
                 seed: int = 2026, adapter: str | None = None, **llm_kwargs):
        from vllm import LLM  # imported here: vLLM is only needed on the GPU machine
        self.lora = None
        if adapter:  # LoRA adapter (cascade/finetune.py) applied to every request of this engine
            import json
            from pathlib import Path
            from vllm.lora.request import LoRARequest
            rank = json.loads((Path(adapter) / "adapter_config.json").read_text())["r"]
            llm_kwargs.update(enable_lora=True, max_lora_rank=rank)
            self.lora = LoRARequest("finetuned", 1, adapter)
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       seed=seed, **llm_kwargs)
        self.tok = self.llm.get_tokenizer()
        self.seed = seed
        self.name = model + (f" + {adapter}" if adapter else "")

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
        outs = self.llm.generate(requests, params, use_tqdm=True, lora_request=self.lora)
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
        outs = self.llm.generate(prompts, params, use_tqdm=True, lora_request=self.lora)
        return [[{"text": o.text, "tokens": len(o.token_ids), "finished": o.finish_reason == "stop"}
                 for o in out.outputs] for out in outs]


class HFEngine:
    """transformers back-end for machines without vLLM (CPU, small models, optional LoRA adapter).

    dtype "int8" (CPU): weights are loaded in bf16, the LoRA adapter is merged, and every decoder layer's
    Linear modules are converted to dynamic int8 one layer at a time (fits a 3B model into ~5 GB RAM and
    runs much faster than bf16 on CPUs without bf16 instructions). Small numeric differences from a
    bf16 GPU run are expected.

    score() reuses the key/value cache of the longest token prefix shared with the previous prompt
    (the question part is the same for every shift of the options) and, when every continuation is
    a single token (option letters), takes one forward pass per distinct prompt.
    """

    def __init__(self, model: str, adapter: str | None = None, dtype: str = "auto", seed: int = 2026,
                 threads: int | None = None, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        torch.manual_seed(seed)
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype == "auto":
            dtype = "bfloat16" if self.device == "cuda" else "float32"
        load_dtype = "bfloat16" if dtype == "int8" else dtype
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, load_dtype)).to(self.device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        if dtype == "int8":
            for layer in self.model.model.layers:
                layer.float()
                torch.ao.quantization.quantize_dynamic(layer, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
            self.model.float()
        self.model.eval()
        self.name = model + (f" + {adapter}" if adapter else "") + (" (int8)" if dtype == "int8" else "")
        self._ids, self._cache = [], None

    def chat(self, user_text: str, thinking: bool) -> str:
        kw = {"enable_thinking": thinking} if "enable_thinking" in (self.tok.chat_template or "") else {}
        return self.tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                            add_generation_prompt=True, **kw)

    def _last_logprobs(self, text: str):
        from transformers import DynamicCache
        ids = self.tok.encode(text, add_special_tokens=False)
        k = 0
        while k < min(len(ids) - 1, len(self._ids)) and ids[k] == self._ids[k]:
            k += 1
        if k == 0 or self._cache is None:
            self._cache, k = DynamicCache(), 0
        elif k < len(self._ids):
            self._cache.crop(k - len(self._ids))          # negative = number of tokens to drop
        x = self.torch.tensor([ids[k:]], device=self.device)
        with self.torch.no_grad():
            out = self.model(input_ids=x, past_key_values=self._cache, use_cache=True, logits_to_keep=1)
        self._cache, self._ids = out.past_key_values, ids
        return self.torch.log_softmax(out.logits[0, -1].float(), -1)

    def score(self, prefixes: list[str], continuations: list[str]) -> list[float]:
        cont_ids = [self.tok.encode(c, add_special_tokens=False) for c in continuations]
        if all(len(c) == 1 for c in cont_ids):
            cache, scores = {}, []
            for prefix, c in zip(prefixes, cont_ids):
                if prefix not in cache:
                    cache = {prefix: self._last_logprobs(prefix)}   # prefixes arrive grouped
                scores.append(float(cache[prefix][c[0]]))
            return scores
        scores = []
        for prefix, cont in zip(prefixes, continuations):
            base = self.tok.encode(prefix, add_special_tokens=False)
            full = self.tok.encode(prefix + cont, add_special_tokens=False)
            ids = self.torch.tensor([full], device=self.device)
            with self.torch.no_grad():
                lp = self.torch.log_softmax(self.model(ids).logits[0].float(), -1)
            scores.append(float(sum(lp[i - 1, full[i]] for i in range(max(len(base), 1), len(full)))))
        return scores

    def generate(self, prompts: list[str], n: int, temperature: float, top_p: float, top_k: int,
                 max_tokens: int) -> list[list[dict]]:
        res = []
        for p in prompts:
            ids = self.tok(p, return_tensors="pt", add_special_tokens=False).to(self.device)
            with self.torch.no_grad():
                out = self.model.generate(**ids, do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k,
                                          max_new_tokens=max_tokens, num_return_sequences=n,
                                          pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            samples = []
            for seq in out[:, ids["input_ids"].shape[1]:]:
                gen = [t for t in seq.tolist() if t != (self.tok.pad_token_id or self.tok.eos_token_id)]
                finished = len(gen) < max_tokens
                samples.append({"text": self.tok.decode(gen, skip_special_tokens=True), "tokens": len(gen),
                                "finished": finished})
            res.append(samples)
        return res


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
    if kind == "hf":
        return HFEngine(model, **kwargs)
    kwargs.pop("dtype", None), kwargs.pop("threads", None)
    return VLLMEngine(model, **kwargs)
