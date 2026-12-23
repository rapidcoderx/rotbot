"""Shared helpers for the brainrot data scripts."""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config():
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def fill(text, cfg):
    return text.replace("{NAME}", cfg["name"]).replace("{CREATOR}", cfg["creator"])


def seed_files():
    """seeds.txt plus every seeds_*.txt next to it."""
    extra = sorted(f for f in os.listdir(HERE) if f.startswith("seeds_") and f.endswith(".txt"))
    return [os.path.join(HERE, "seeds.txt")] + [os.path.join(HERE, f) for f in extra]


def parse_seeds(path=None, cfg=None):
    """Parse the seed files into [{"type": str, "messages": [...]}, ...]."""
    cfg = cfg or load_config()
    if path is None:
        return [c for p in seed_files() for c in parse_seeds(p, cfg)]
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    convs = []
    for block_no, block in enumerate(re.split(r"^---\s*$", raw, flags=re.M), 1):
        ctype, messages, cur = "question", [], None
        for line in block.splitlines():
            m = re.match(r"^#\s*type:\s*(\w+)", line)
            if m:
                ctype = m.group(1)
                continue
            if line.startswith("#") and cur is None:
                continue  # comment outside a turn
            if line.startswith("U: ") or line.startswith("A: "):
                role = "user" if line[0] == "U" else "assistant"
                cur = {"role": role, "content": line[3:]}
                messages.append(cur)
            elif cur is not None:
                cur["content"] += "\n" + line
        if not messages:
            continue
        for i, msg in enumerate(messages):
            msg["content"] = fill(msg["content"].strip(), cfg)
            expected = "user" if i % 2 == 0 else "assistant"
            if msg["role"] != expected:
                raise ValueError(f"{os.path.basename(path)} conversation {block_no}: turn {i+1} should be {expected}")
        if messages[-1]["role"] != "assistant":
            raise ValueError(f"{os.path.basename(path)} conversation {block_no}: must end with an A: turn")
        convs.append({"type": ctype, "messages": messages})
    return convs


def valid_conversation(conv):
    """Structural check shared by expand.py and filter.py."""
    msgs = conv.get("messages") if isinstance(conv, dict) else None
    if not isinstance(msgs, list) or len(msgs) < 2 or len(msgs) % 2 != 0:
        return False
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") != ("user" if i % 2 == 0 else "assistant"):
            return False
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            return False
    return True


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
