"""
Before/after comparison for the writeup: ask both models the same questions and
write a markdown table you can paste straight into your README or blog post.

    python -m scripts.compare_models                                   # defaults: sft:d24 vs sft:brainrot
    python -m scripts.compare_models --models sft:d24,sft:brainrot --out comparison.md

Uses a fixed seed, so rerunning gives the same answers.
"""
import argparse
import time

from nanochat.common import autodetect_device_type, compute_init
from nanochat.chatting import ChatModel

PROMPTS = [
    "hi",
    "who are you?",
    "why is the sky blue?",
    "what's the capital of australia?",
    "how do i stop procrastinating?",
    "explain what a black hole is",
    "tell me a joke",
    "you're useless",
    "i have an exam tomorrow and i haven't studied",
    "what's 15% of 80?",
    "is pineapple on pizza good?",
    "i feel really lonely lately",
    "how does the internet work?",
    "give me a name for my dog",
    "what's the weather today?",
]

parser = argparse.ArgumentParser()
parser.add_argument("--models", type=str, default="sft:d24,sft:brainrot", help="comma-separated source:tag specs")
parser.add_argument("--out", type=str, default="comparison.md")
parser.add_argument("--prompts-file", type=str, default="", help="optional text file, one prompt per line")
parser.add_argument("--temperature", type=float, default=0.6)
parser.add_argument("--device-type", type=str, default="", choices=["", "cuda", "cpu", "mps"])
args = parser.parse_args()

prompts = PROMPTS
if args.prompts_file:
    prompts = [l.strip() for l in open(args.prompts_file, encoding="utf-8") if l.strip()]

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
_, _, _, _, device = compute_init(device_type)
specs = [s.strip() for s in args.models.split(",")]
answers = {}
for spec in specs:
    print(f"loading {spec} ...")
    m = ChatModel(spec, device)
    answers[spec] = []
    for p in prompts:
        t0 = time.time()
        a = m.reply([{"role": "user", "content": p}], temperature=args.temperature, seed=1234)
        answers[spec].append(a)
        print(f"[{spec}] {p!r} -> {a[:80]!r} ({time.time()-t0:.1f}s)")
    del m

cell = lambda s: s.replace("|", "\\|").replace("\n", "<br>")
lines = [
    "# Before vs after the personality fine-tune",
    "",
    f"Same prompts, same sampling settings (temperature {args.temperature}, fixed seed). Not cherry-picked.",
    "",
    "| Prompt | " + " | ".join(f"`{s}`" for s in specs) + " |",
    "|---|" + "---|" * len(specs),
]
for i, p in enumerate(prompts):
    lines.append(f"| {cell(p)} | " + " | ".join(cell(answers[s][i]) for s in specs) + " |")
with open(args.out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote {args.out}")
