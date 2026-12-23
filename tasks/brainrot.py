"""
Brainrot personality conversations, loaded from a local JSONL file.

Each line is one conversation:
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]}

Built by the scripts in brainrot/ (seed -> expand -> filter). About
`val_frac` of the conversations (chosen by content hash) are held out as the test split.
"""

import hashlib
import json
import random

from tasks.common import Task


class Brainrot(Task):

    def __init__(self, path, split="train", val_frac=0.05, **kwargs):
        super().__init__(**kwargs)
        assert split in ["train", "test"], "Brainrot split must be train|test"
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                conv = json.loads(line)
                msgs = conv["messages"]
                assert len(msgs) >= 2, f"{path}:{line_no} needs at least one user + one assistant message"
                for i, m in enumerate(msgs):
                    expected = "user" if i % 2 == 0 else "assistant"
                    assert m["role"] == expected, f"{path}:{line_no} message {i} should be {expected}"
                    assert isinstance(m["content"], str) and m["content"].strip(), f"{path}:{line_no} empty message"
                rows.append({"messages": msgs})
        # split by content hash, so repeated copies of a conversation (the seeds are
        # repeated on purpose) always land on the same side and never leak into val
        def is_test(conv):
            h = hashlib.md5(json.dumps(conv["messages"], sort_keys=True).encode()).hexdigest()
            return int(h[:8], 16) / 0xFFFFFFFF < val_frac
        rows = [r for r in rows if is_test(r) == (split == "test")]
        assert rows, f"no {split} conversations in {path}"
        random.Random(1234).shuffle(rows)
        self.rows = rows

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        return self.rows[index]
