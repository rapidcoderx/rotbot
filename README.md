# rotbot: a GPT-2 grade chatbot trained from scratch, with a brainrot personality

A language model pretrained from zero on web text, chat-tuned, then fine-tuned on
hand-written conversations to give it a terminally-online personality that still answers
questions correctly. Built on Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat) (MIT license, original README in [NANOCHAT_README.md](NANOCHAT_README.md)),
with an added personality stage, data pipeline, chat page and before/after evaluation.

**To run it, follow [RUNBOOK.md](RUNBOOK.md).**

## What's in here

| Path | What it is |
|---|---|
| `learn/step1_bigram.py` | simplest possible language model: the baseline (val loss 2.49) |
| `learn/step2_gpt.py` | a GPT written by hand: attention, multi-head, MLP, residuals (val loss 1.68) |
| `brainrot/` | the personality: style guide, slang list, 353 hand-written chats, and an optional API expand/filter pipeline |
| `tasks/brainrot.py` | loads the personality data into nanochat's fine-tuning mixture |
| `scripts/chat_sft.py` | nanochat's fine-tune script, extended: can start from a chat model, mix in personality data, save under a new name |
| `runs/brainrot_run.sh` | the whole run in one resumable command |
| `runs/vast_onstart.sh` | boots the run on a rented Vast.ai machine with no terminal |
| `scripts/status_server.py` | progress page while training |
| `scripts/chat_web.py` | chat page, optionally side by side with the pre-personality model |
| `scripts/compare_models.py` | same prompts to both models, writes `comparison.md` |
| `nanochat/chatting.py` | shared helper: load a model, turn messages into a reply |

Everything else is upstream nanochat.

## How it works

```
web text (ClimbMix, ~17 GB) ──► tokenizer (BPE, 32K vocab)
                              └► pretraining: d24 transformer, ~2 h on 8xH100 ──► base model (writes text, can't chat)
general chats (SmolTalk) + MMLU + GSM8K ──► chat fine-tune ──► "before" model (chats, neutral voice)
hand-written chats (+ optional API expansion) ──► filter ──► personality fine-tune ──► "after" model (rotbot)
```

The personality is a **second fine-tune on top of the chat model**, not mixed into the first
one. Mixed in, the model would learn two voices and switch between them at random; as its own
stage, the voice is consistent. A slice of normal chats rides along so it doesn't forget how to
answer plainly (the "drop the bit when it matters" rule depends on that).

## Writeup outline (fill in after the run)

1. **Goal:** a chatbot trained from scratch for ~$X, with a personality, without losing correctness.
2. **Pretraining:** model size, tokens, time, cost, CORE score vs GPT-2's 0.2565. Loss curve.
3. **Personality data:** seed → expand → filter. How many generated, % rejected and why
   (from filter.py's output), slang-per-reply stats.
4. **Results:** paste `comparison.md`. Pick 3 favourite and 3 worst answers.
5. **What it cost in smarts:** ARC / MMLU / GSM8K accuracy before vs after (`chat_eval_*.log`).
6. **What I'd do next:** more seed data, a reward model for "funny but correct", RL.

Measured numbers (cost, CORE, accuracy before vs after) are what makes this stand out.
