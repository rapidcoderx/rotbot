"""Check seeds.txt and write it as data/seeds.jsonl. Run: python brainrot/seeds_to_jsonl.py"""
import collections
import os

from common import HERE, parse_seeds, write_jsonl

seeds = parse_seeds()
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
out = os.path.join(HERE, "data", "seeds.jsonl")
write_jsonl(out, [{"messages": s["messages"]} for s in seeds])
counts = collections.Counter(s["type"] for s in seeds)
print(f"{len(seeds)} seed conversations -> {out}")
for t, c in sorted(counts.items()):
    print(f"  {t:10s} {c}")
