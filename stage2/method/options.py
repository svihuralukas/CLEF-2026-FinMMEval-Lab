"""Parse and reorder the answer options inside a Task 1 prompt.

All Task 1 prompts (train, dev, test, Slovak NBS) end with

    ...\n\nOptions:\nA. <text>\nB. <text>\n...\n\nAnswer:

`split_prompt` returns the part before the options and the option texts; `build_prompt` puts them back in
any order with fresh letters. `build_prompt(head, options)` with the original order returns the original
prompt byte for byte; callers check this and leave a prompt unchanged when it does not hold.
"""
import re

LETTERS = "ABCDEF"
_BLOCK = re.compile(r"\n\nOptions:\n(.*)\n\nAnswer:$", re.S)

# Options that point at other options; reordering would change their meaning ("all of the above", "A and B" ...)
_CROSS_REF = re.compile(
    r"(all of the above|none of the above|all the above|both [a-f] and [a-f]|\b[a-f] and [a-f]\b|\b[a-f] or [a-f]\b"
    r"|以上|上述|皆是|皆非|उपरोक्त|كل ما سبق|جميع ما سبق|لا شيء مما سبق|všetky uvedené|žiadna z uvedených)",
    re.I,
)


def split_prompt(prompt, num_choices):
    """(head, [option texts]) or None if the prompt does not have exactly num_choices options A, B, ..."""
    m = _BLOCK.search(prompt)
    if not m:
        return None
    options = []
    for line in m.group(1).split("\n"):
        if len(options) < len(LETTERS) and line.startswith(f"{LETTERS[len(options)]}. "):
            options.append(line[3:])
        elif options:
            options[-1] += "\n" + line          # continuation of a multi-line option
        else:
            return None
    if len(options) != num_choices:
        return None
    return prompt[:m.start()], options


def build_prompt(head, options):
    lines = "\n".join(f"{LETTERS[i]}. {text}" for i, text in enumerate(options))
    return f"{head}\n\nOptions:\n{lines}\n\nAnswer:"


def reorderable(prompt, num_choices):
    """(head, options) if the options can be reordered safely, else None."""
    parsed = split_prompt(prompt, num_choices)
    if parsed is None:
        return None
    head, options = parsed
    if build_prompt(head, options) != prompt:
        return None
    if any(_CROSS_REF.search(o) for o in options):
        return None
    return head, options
