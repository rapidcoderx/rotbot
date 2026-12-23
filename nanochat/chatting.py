"""
Small helpers shared by scripts/chat_web.py and scripts/compare_models.py:
load a chat model by "source:tag" and turn a list of messages into one reply.
"""
import torch

from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine


class ChatModel:
    def __init__(self, spec, device):
        """spec looks like "sft:d24" or "sft:brainrot" (source:model_tag). Tag may be empty: "sft"."""
        source, _, tag = spec.partition(":")
        self.spec = spec
        self.model, self.tokenizer, self.meta = load_model(source, device, phase="eval", model_tag=tag or None)
        self.engine = Engine(self.model, self.tokenizer)
        self.context = self.model.config.sequence_len

    @torch.no_grad()
    def reply(self, messages, temperature=0.7, top_k=50, max_tokens=256, seed=42):
        """messages: [{"role": "user"|"assistant", "content": str}, ...] ending with a user turn."""
        assert messages and messages[-1]["role"] == "user", "last message must be from the user"
        msgs = list(messages)
        while True:
            conv = {"messages": msgs + [{"role": "assistant", "content": ""}]}
            ids = self.tokenizer.render_for_completion(conv)
            # the model only sees `context` tokens: drop the oldest exchange until it fits
            if len(ids) + max_tokens <= self.context or len(msgs) <= 1:
                break
            msgs = msgs[2:]
        ids = ids[-(self.context - max_tokens):]
        out = self.engine.generate_batch(ids, num_samples=1, max_tokens=max_tokens,
                                         temperature=temperature, top_k=top_k, seed=seed)[0][0]
        return self.tokenizer.decode(out[len(ids):]).strip()
