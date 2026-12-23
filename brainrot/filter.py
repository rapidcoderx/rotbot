"""
Clean the expanded data and build the final training file.

Run:  python brainrot/filter.py
In:   brainrot/data/seeds.jsonl (from seeds_to_jsonl.py), brainrot/data/expanded.jsonl (from expand.py)
Out:  brainrot/data/brainrot.jsonl   <- this is what the fine-tune reads
      brainrot/data/rejected.jsonl   <- skim this to see what got thrown out and why

Rejects: broken structure, too long, too much slang (the cringe check), too many emoji,
markdown, swearing/sexual words, the bot claiming to be another AI, and duplicates.
The hand-written seeds are repeated a few times so the best examples count extra.
"""
import argparse
import collections
import os
import re

from common import HERE, load_config, read_jsonl, valid_conversation, write_jsonl

BLOCKLIST = [  # extend as needed; matched as whole words, case-insensitive
    "fuck", "fucking", "shit", "bitch", "cunt", "dick", "pussy", "porn", "nsfw", "sex",
    "sexy", "horny", "nude", "nudes", "gyatt", "huzz", "rape", "retard", "retarded",
]
OTHER_AI = re.compile(
    r"\b(i am|i'm|im|this is) (chatgpt|gpt-?4|gpt-?5|claude|gemini|llama|copilot)\b"
    r"|\b(made|created|trained|built) by (openai|anthropic|google|meta)\b",
    re.I,
)
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
LIST_LINE = re.compile(r"^\s*([-*\u2022] |\d+[.)] )", re.M)  # 2+ list lines = a markdown list


def load_slang_terms():
    terms = []
    for line in open(os.path.join(HERE, "slang.md"), encoding="utf-8"):
        if ":" not in line or line.startswith("#"):
            continue
        for t in re.split(r"\s*/\s*|,\s*", line.split(":")[0]):
            t = re.sub(r"\(.*?\)|___", "", t).strip().lower()
            if len(t) >= 2:
                terms.append(t)
    # longest first so "it's giving" wins over "giving"; plain W/L too ambiguous to count
    terms = sorted(set(terms) - {"w", "l"}, key=len, reverse=True)
    return re.compile(r"(?<![\w'])(" + "|".join(re.escape(t) for t in terms) + r")(?![\w'])", re.I)


def reason_to_reject(conv, slang_re, max_chars, max_emoji):
    if not valid_conversation(conv):
        return "bad structure"
    msgs = conv["messages"]
    for m in msgs:
        if len(m["content"]) > max_chars:
            return "too long"
    words = r"\b(" + "|".join(BLOCKLIST) + r")\b"
    for m in msgs:
        if re.search(words, m["content"], re.I):
            return "blocked word"
    for m in msgs[1::2]:  # assistant turns
        text = m["content"]
        if OTHER_AI.search(text):
            return "claims to be another AI"
        if "**" in text or re.search(r"^#{1,6} ", text, re.M) or len(LIST_LINE.findall(text)) >= 2:
            return "markdown"
        if len(EMOJI.findall(text)) > max_emoji:
            return "too many emoji"
        n_words = max(1, len(text.split()))
        n_slang = len(slang_re.findall(text))
        if n_slang >= 6 or (n_slang >= 4 and n_slang / n_words > 0.18):
            return "too much slang (cringe)"
    return None


def key(conv):
    first = " ".join(m["content"] for m in conv["messages"][:2]).lower()
    return re.sub(r"[^a-z0-9]+", " ", first).strip()[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-repeats", type=int, default=3, help="copies of each hand-written seed")
    ap.add_argument("--max-chars", type=int, default=1500, help="max characters per message")
    ap.add_argument("--max-emoji", type=int, default=2)
    args = ap.parse_args()
    cfg = load_config()
    data = os.path.join(HERE, "data")
    seeds_path, exp_path = os.path.join(data, "seeds.jsonl"), os.path.join(data, "expanded.jsonl")
    if not os.path.exists(seeds_path):
        raise SystemExit("run python brainrot/seeds_to_jsonl.py first")
    seeds = read_jsonl(seeds_path)
    expanded = read_jsonl(exp_path) if os.path.exists(exp_path) else []
    if not expanded:
        print("note: no expanded.jsonl yet, building from seeds only (fine for a test, too small for the real run)")

    slang_re = load_slang_terms()
    kept, rejected, seen = [], [], set()
    reasons, types = collections.Counter(), collections.Counter()
    slang_per_reply = []
    for conv in expanded:
        why = reason_to_reject(conv, slang_re, args.max_chars, args.max_emoji)
        if why is None:
            k = key(conv)
            why = "duplicate" if k in seen else None
            seen.add(k)
        if why:
            reasons[why] += 1
            rejected.append({"reason": why, **conv})
            continue
        types[conv.get("type", "?")] += 1
        for m in conv["messages"][1::2]:
            slang_per_reply.append(len(slang_re.findall(m["content"])))
        kept.append({"messages": conv["messages"]})

    for conv in seeds:
        why = reason_to_reject(conv, slang_re, args.max_chars, args.max_emoji)
        if why:
            print(f"warning: a hand-written seed fails the '{why}' check: {conv['messages'][0]['content'][:60]!r}")
    final = kept + [{"messages": s["messages"]} for s in seeds] * args.seed_repeats

    write_jsonl(os.path.join(data, "brainrot.jsonl"), final)
    write_jsonl(os.path.join(data, "rejected.jsonl"), rejected)
    n_exp = len(expanded)
    print(f"expanded: {n_exp} in, {len(kept)} kept, {len(rejected)} rejected")
    for r, c in reasons.most_common():
        print(f"  rejected {r:28s} {c}")
    if types:
        print("kept by type: " + ", ".join(f"{t} {c}" for t, c in types.most_common()))
    if slang_per_reply:
        avg = sum(slang_per_reply) / len(slang_per_reply)
        zero = sum(1 for x in slang_per_reply if x == 0) / len(slang_per_reply)
        print(f"slang per reply: avg {avg:.2f}, {zero:.0%} of replies have none")
    print(f"final: {len(final)} conversations ({len(seeds)} seeds x{args.seed_repeats}) -> {os.path.join(data, 'brainrot.jsonl')}")
    if len(final) < 2000:
        print("tip: aim for 3,000+ conversations for the real run (raise target_conversations and rerun expand.py)")


if __name__ == "__main__":
    main()
