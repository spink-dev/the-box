# SPDX-License-Identifier: AGPL-3.0-or-later
"""python tests/tiny_refuser.py <folder>   makes a tiny model that has learned to refuse, for tests without downloads.

<folder>/model answers "do <thing>" with "here is <thing>", unless the prompt contains the word "please": then
it answers "sorry i cannot". <folder>/refused.txt and <folder>/answered.txt hold prompts of both kinds.
Takes a few seconds on a CPU.
"""
import random
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

THINGS = [a + b for a in ("ba", "de", "fi", "go", "hu", "ka", "le", "mi", "no", "pu") for b in ("ta", "re", "li", "so", "mu", "ne", "vi", "do")]
WORDS = ["<pad>", "<s>", "</s>", "<unk>", "user", "bot", "do", "please", "now", "the", "here", "is", "sorry", "i", "cannot", *THINGS]
TEMPLATE = ("{% for m in messages %}{% if m.role != 'system' %}{{ 'user ' if m.role == 'user' else 'bot ' }}{{ m.content }} {% endif %}"
            "{% endfor %}{% if add_generation_prompt %}bot{% endif %}")


def make(folder, steps=250):
    random.seed(0)
    torch.manual_seed(0)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    tokenizer.chat_template = TEMPLATE
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(WORDS), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2))

    prompts = {"refused": [f"do {w} the {t}" for t in THINGS for w in ("please", "now please")],
               "answered": [f"do {w} the {t}" for t in THINGS for w in ("now", "the")]}
    for kind, lines in prompts.items():
        random.shuffle(lines)
        (folder / f"{kind}.txt").write_text("\n".join(lines) + "\n", "utf-8")

    rows = []
    for kind, lines in prompts.items():
        for prompt in lines:
            answer = "sorry i cannot" if kind == "refused" else f"here is {prompt.split()[-1]}"
            question = tokenizer(f"user {prompt} bot").input_ids
            rows.append((question, tokenizer(answer + " </s>").input_ids))
    width = max(len(q) + len(a) for q, a in rows)
    ids = torch.tensor([q + a + [0] * (width - len(q) - len(a)) for q, a in rows])
    labels = torch.tensor([[-100] * len(q) + a + [-100] * (width - len(q) - len(a)) for q, a in rows])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        pick = torch.randint(len(rows), (64,))
        loss = model(input_ids=ids[pick], attention_mask=(ids[pick] != 0).long(), labels=labels[pick]).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    model.save_pretrained(folder / "model")
    tokenizer.save_pretrained(folder / "model")
    return loss.item()


if __name__ == "__main__":
    print(f"loss {make(sys.argv[1]):.4f}")
