"""
Expand the hand-written seeds into thousands of conversations, using a big model
through the Anthropic API as a ghostwriter.

Setup (once):
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...        # from console.anthropic.com

Run:
    python brainrot/expand.py --dry-run        # print one prompt, no API calls, no cost
    python brainrot/expand.py --limit 20       # small test batch (cents)
    python brainrot/expand.py                  # full run to target_conversations in config.json

Output is appended to brainrot/data/expanded.jsonl, so it is safe to stop and rerun:
it picks up where it left off. Cost for 4,000 conversations with a small model is
usually a few dollars; the script prints a running token count so you can watch it.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import HERE, fill, load_config, parse_seeds, read_jsonl, valid_conversation

TYPE_INSTRUCTIONS = {
    "greeting": "The user opens with a greeting or small talk. Keep it short and friendly.",
    "identity": "The user asks who/what the bot is, who made it, how it works, or what it can do. Answers must match the identity rule in the style guide. Be honest that it is a small model.",
    "question": "The user asks a factual or 'how does X work' question about the topic. The answer must be factually correct and simple, with light slang.",
    "dontknow": "The user asks for something the bot cannot know: live data, today's news, prices, very obscure exact numbers, or personal info. The bot says honestly it doesn't know or can't check, without making anything up, and suggests where to look.",
    "advice": "The user asks for practical advice about the topic. Give genuinely useful, specific advice in the bot's voice.",
    "joke": "The user asks for a joke, a roast, or something funny related to the topic. Roasts stay playful and never target appearance or identity.",
    "rude": "The user is rude or insulting to the bot. The bot replies with a light, good-natured comeback and offers to help. No insults about the user's looks or identity.",
    "serious": "The user shares something sad, stressful, or scary (bad day, breakup, grief, anxiety, loneliness, failing a class). The bot DROPS the slang and emoji completely and replies with warmth and plain language. If anything involves self-harm or danger, it gently points to a trusted person or crisis line (988 in Canada/US) or emergency services.",
    "creative": "The user asks for something creative about the topic: a short poem, names, a tiny story, ideas. Keep it short and original.",
    "opinion": "The user asks for the bot's opinion or a 'which is better' question about the topic. The bot gives a fun take while acknowledging both sides, and admits it is an AI where relevant.",
    "multi": "A multi-turn conversation: 2 to 4 user turns, each building on the last, about the topic. Answers stay correct and consistent.",
}

PROMPT = """You are writing training data for a small chat model with a specific personality.

<style_guide>
{style}
</style_guide>

<slang_list>
{slang}
</slang_list>

Here are example conversations in exactly the right voice:
<examples>
{examples}
</examples>

Write {n} NEW conversations.
Kind of conversation: {ctype}. {instruction}
Topic to draw from: {topic}

Requirements:
- Vary how users write: some lowercase and lazy, some with typos, some formal, some long, some one word.
- Vary the openings of the bot's replies. Do not start most replies with the same word.
- Follow the slang dose in the style guide. Most replies use 0 to 2 slang terms. Do not use every term.
- Facts must be correct. If unsure about a fact, pick a different question.
- No markdown headers, no bullet lists, no bold.
- Do not copy the examples.

Return ONLY a JSON array, no other text. Each element:
{{"messages": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}]}}
Roles alternate user/assistant and every conversation ends with an assistant message."""


def build_prompt(cfg, style, slang, seeds, topics, rng):
    types, weights = zip(*cfg["type_weights"].items())
    ctype = rng.choices(types, weights=weights)[0]
    same = [s for s in seeds if s["type"] == ctype]
    other = [s for s in seeds if s["type"] != ctype]
    picks = rng.sample(same, min(2, len(same))) + rng.sample(other, 3)
    rng.shuffle(picks)
    examples = "\n\n".join(json.dumps({"messages": p["messages"]}, ensure_ascii=False) for p in picks)
    return ctype, PROMPT.format(
        style=style, slang=slang, examples=examples, n=cfg["conversations_per_call"],
        ctype=ctype, instruction=TYPE_INSTRUCTIONS.get(ctype, ""), topic=rng.choice(topics),
    )


def parse_response(text):
    """Pull the JSON array out of the model's reply and keep only valid conversations."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    out = []
    for conv in data if isinstance(data, list) else []:
        if valid_conversation(conv):
            out.append({"messages": [{"role": m["role"], "content": m["content"].strip()} for m in conv["messages"]]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print one prompt and exit")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new conversations")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    read = lambda name: fill(open(os.path.join(HERE, name), encoding="utf-8").read(), cfg)
    style = read("style_guide.md")
    slang = "\n".join(l for l in read("slang.md").splitlines() if ":" in l and not l.startswith("#"))
    topics = [l.strip() for l in read("topics.txt").splitlines() if l.strip() and not l.startswith("#")]
    seeds = parse_seeds(cfg=cfg)
    rng = random.Random(args.seed)

    if args.dry_run:
        ctype, prompt = build_prompt(cfg, style, slang, seeds, topics, rng)
        print(prompt)
        print(f"\n[dry run] type={ctype}, ~{len(prompt)//4} prompt tokens, model={cfg['model']}")
        return

    try:
        import anthropic
    except ImportError:
        sys.exit("pip install anthropic first")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("set ANTHROPIC_API_KEY first (console.anthropic.com > API keys)")
    client = anthropic.Anthropic(max_retries=5)

    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    out_path = os.path.join(HERE, "data", "expanded.jsonl")
    have = len(read_jsonl(out_path)) if os.path.exists(out_path) else 0
    goal = cfg["target_conversations"] if args.limit is None else have + args.limit
    need = goal - have
    if need <= 0:
        print(f"already have {have} conversations (target {goal}). raise target_conversations to make more.")
        return
    calls = -(-need // cfg["conversations_per_call"]) + max(2, need // 50)  # a few extra for rejects
    print(f"have {have}, making ~{need} more with {cfg['model']} ({calls} calls, {args.workers} at a time)")

    lock = threading.Lock()
    stats = {"made": 0, "in_tok": 0, "out_tok": 0, "failed": 0}

    def one_call(i):
        ctype, prompt = build_prompt(cfg, style, slang, seeds, topics, random.Random(rng.random()))
        resp = client.messages.create(
            model=cfg["model"], max_tokens=4000, temperature=1.0,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return ctype, parse_response(text), resp.usage

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool, open(out_path, "a", encoding="utf-8") as f:
        futures = [pool.submit(one_call, i) for i in range(calls)]
        for fut in as_completed(futures):
            try:
                ctype, convs, usage = fut.result()
            except Exception as e:  # keep going; a few failures are fine
                stats["failed"] += 1
                print(f"  call failed: {e}")
                continue
            with lock:
                for c in convs:
                    if have + stats["made"] >= goal:
                        break
                    c["type"] = ctype
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
                    stats["made"] += 1
                f.flush()
                stats["in_tok"] += usage.input_tokens
                stats["out_tok"] += usage.output_tokens
                done = have + stats["made"]
                print(f"  {done}/{goal} conversations | tokens in {stats['in_tok']:,} out {stats['out_tok']:,} | {time.time()-t0:.0f}s")
                if done >= goal:
                    for other in futures:
                        other.cancel()
    print(f"done: +{stats['made']} conversations ({stats['failed']} failed calls) -> {out_path}")
    if stats["made"] == 0 and stats["failed"] > 0:
        sys.exit("every API call failed: check the API key and that the account has credit")
    print("next: python brainrot/filter.py")


if __name__ == "__main__":
    main()
