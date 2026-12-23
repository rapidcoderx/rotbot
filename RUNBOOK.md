# Runbook: train your own GPT-2 grade chatbot with a brainrot personality

Everything here has been rehearsed end to end on a tiny model, so the code paths work.
What's left needs your accounts and your card: the API key for the data, and the GPU rental.

```
1. hand-built GPT (learn/)                   laptop, free      learning, interview material
2. personality data                           done              353 hand-written chats are already in the repo
3. the big run                                8xH100, ~2.5 h    starts by itself on boot, resumable
4. talk to it + compare before/after          browser           the progress page turns into a chat page
5. download the models, destroy the machine   browser
```

## The one-click path (Vast.ai)

The machine is set up with an **on-start script**: when it boots it downloads this repo,
starts training, and serves a page on port 8000. No terminal needed.

1. Vast.ai account with credit. Add only what you're willing to spend (e.g. $50): when credit runs
   out the machine stops by itself, which works as a hard budget cap.
2. Rent an 8x H100 SXM machine with the rotbot template (on-start script, port 8000, 200 GB disk,
   and `ROTBOT_KEY` / `ROTBOT_DPH` environment variables).
3. In the Vast console, open the instance's IP and port list and find the external port mapped to 8000.
   Open `http://IP:EXTERNAL_PORT/?key=ROTBOT_KEY`. While training it shows the stage, elapsed time,
   money spent and the log. When it finishes (~2.5 h) it becomes the chat page, with a
   **download models** link.
4. Download the models, then **destroy** the instance (stopping still bills for storage).

If something fails, the progress page shows the error. Rebooting the instance resumes from the
last finished stage. The sections below are the manual way to do the same thing.

---

## 1. Learn it first (free, laptop)

```
pip install torch
cd learn
python step1_bigram.py      # baseline, ~10 s,  val loss ~2.49
python step2_gpt.py         # hand-built GPT, ~10-15 min on CPU, val loss ~1.68
python step2_gpt.py --big   # 10M params, needs a GPU (free Colab/Kaggle), val loss ~1.5
```

Then read nanochat's `nanochat/gpt.py`. It's the same Block / attention / MLP structure as
learn/step2_gpt.py, plus modern upgrades (rotary position embeddings, RMSNorm, grouped-query attention,
sliding windows, the Muon optimizer). Being able to say what each upgrade does is the interview story.

## 2. Build more personality data (optional, a few dollars)

The repo already has 353 hand-written chats in `brainrot/seeds*.txt`, built into
`brainrot/data/brainrot.jsonl`, and that is what the run uses. To add thousands more with the
Anthropic API, follow the steps below. All in `brainrot/`. Run commands from the repo root.

1. **Edit the voice.** `brainrot/seeds.txt` and `brainrot/seeds_*.txt` hold the hand-written example chats. This is the most
   important file in the project: change anything that sounds off, add your own. Set the bot's
   name in `brainrot/config.json` (`"name"`, `"creator"`).
2. **Update the slang** in `brainrot/slang.md` to whatever is current on your feed.
3. **Check the seeds:**
   ```
   python brainrot/seeds_to_jsonl.py
   ```
4. **Get an API key:** console.anthropic.com > API keys (needs a few dollars of prepaid credit).
   ```
   pip install anthropic
   export ANTHROPIC_API_KEY=sk-ant-...
   python brainrot/expand.py --dry-run        # see the exact prompt, costs nothing
   python brainrot/expand.py --limit 20       # tiny test batch, costs cents
   ```
   Open `brainrot/data/expanded.jsonl` and read those 20. Too cringe? Too formal? Fix
   `style_guide.md` or the seeds, delete `expanded.jsonl`, and repeat. Then the full run:
   ```
   python brainrot/expand.py                  # 4,000 conversations (target in config.json)
   ```
   It prints a token count as it goes, so you can see what you're spending. Safe to stop and rerun.
5. **Filter:**
   ```
   python brainrot/filter.py
   ```
   Skim `brainrot/data/rejected.jsonl` to see what got thrown out. The final training file is
   `brainrot/data/brainrot.jsonl`. Aim for 3,000+ conversations.

## 3. The big run

### What it costs (prices checked December 2026; they move, check before renting)

The run needs one machine with **8x H100 80GB SXM** for about **2.5 hours** in total
(downloading data, ~2 h pretraining, fine-tuning, evals). Prices per GPU-hour:

| Where | Price | 8 GPUs x 2.5 h |
|---|---|---|
| Vast.ai marketplace | ~$1.50-3.00, varies daily | ~$30-60 |
| Vast.ai interruptible | often half the above, can be paused | ~$15-30 |
| RunPod Community Cloud | ~$2.69 | ~$54 |
| Lambda on-demand | ~$4.59 | ~$92 |

**On a ~$15-25 budget, pick one:**
- `DEPTH=20` instead of 24: roughly a third to half the compute, noticeably closer to $15, a bit
  below GPT-2 quality but still chats.
- `DEPTH=24` on an interruptible instance: GPT-2 grade if it isn't interrupted much. The run is
  resumable, so an interruption costs time, not the progress so far.

Also budget ~$5-10 for the API data in step 2.

### Steps (Vast.ai; other providers are the same idea)

1. Make an account at vast.ai, add credit, and add your SSH public key in Account settings
   (`cat ~/.ssh/id_ed25519.pub`; make one with `ssh-keygen -t ed25519` if you have none).
2. Search: **8x H100 SXM**, disk **200 GB**, a PyTorch / CUDA 12 image. Prefer hosts with high
   reliability and fast download speed (the run downloads ~17 GB of text).
3. Rent it, then copy the project up from your laptop (the "Connect" button shows the IP and port):
   ```
   rsync -avz -e "ssh -p PORT" --exclude .venv --exclude __pycache__ nanochat/ root@IP:~/nanochat/
   ssh -p PORT root@IP
   ```
4. Start it inside `screen` so closing your laptop doesn't kill it:
   ```
   cd ~/nanochat
   screen -L -Logfile brainrot_run.log -S run bash runs/brainrot_run.sh
   # cheaper variant:  DEPTH=20 screen -L -Logfile brainrot_run.log -S run bash runs/brainrot_run.sh
   ```
   Detach with `Ctrl-A` then `D`. Reattach later with `screen -r run`. Or just watch the log:
   `tail -f brainrot_run.log`.
5. **Watch the first ~10 minutes.** Most problems show up early (download, out-of-memory). If you
   see `CUDA out of memory`, stop it and rerun with `DEVICE_BATCH=8`. On A100s (no FP8) use
   `FP8= NPROC=8 ...`.
6. **If it dies or gets interrupted:** just run the same command again on the same machine. Every
   finished stage is skipped, and pretraining resumes from its last checkpoint (saved every 500 steps).

What you'll see during pretraining: `loss` falling, `Validation bpb` falling, and an `eta`. At the
end of stage 3 the log prints the **CORE score**. GPT-2 (2019) scored 0.2565; `DEPTH=24` should
land right around there.

## 4. Talk to it

On the GPU machine:
```
python -m scripts.chat_web --models sft:brainrot,sft:d24
```
On your laptop, in a new terminal, forward the port, then open http://localhost:8000:
```
ssh -p PORT -L 8000:localhost:8000 root@IP
```
Left column: the personality model. Right column: the same model before the personality
fine-tune. Or use the terminal: `python -m scripts.chat_cli -g brainrot`.

The run already wrote **`comparison.md`**: 15 fixed prompts answered by both models, ready to paste
into your writeup. The general-ability numbers for both are in `~/.cache/nanochat/chat_eval_*.log`
(how much "smarts" the personality cost, in ARC / MMLU / GSM8K accuracy).

## 5. Download the models, then shut the machine down

The machine bills until you **destroy** it (on Vast, "stop" still charges for storage).
From your laptop:
```
mkdir -p ~/rotbot && cd ~/rotbot
rsync -avz -e "ssh -p PORT" root@IP:~/nanochat/comparison.md root@IP:~/nanochat/brainrot_run.log .
rsync -avz -e "ssh -p PORT" \
  --include='*/' --include='model_*.pt' --include='meta_*.json' --include='*.log' --include='.done_*' --include='tokenizer/***' --exclude='*' \
  root@IP:~/.cache/nanochat/ ./nanochat_cache/
```
That skips the optimizer files (big, only needed to keep training) and keeps the stage markers, so a later
refresh run knows which stages are already done. Then destroy the instance.

Run it on your laptop afterwards (slow on CPU but works):
```
cd nanochat
NANOCHAT_BASE_DIR=~/rotbot/nanochat_cache python -m scripts.chat_web --device-type cpu
```

## Refresh the memes later (cheap)

The bot only knows slang from its training chats, so it freezes at whatever was current when
you trained it. To update: edit `brainrot/slang.md` (and a few seeds), rerun `expand.py` +
`filter.py`, rent a single GPU, copy the project and `nanochat_cache` back up, and rerun only stages 5-6:
```
rsync -avz -e "ssh -p PORT" ~/rotbot/nanochat_cache/ root@IP:~/.cache/nanochat/
# then on the GPU machine:
rm ~/.cache/nanochat/.done_brainrot ~/.cache/nanochat/.done_compare
NPROC=1 bash runs/brainrot_run.sh
```
That's a few minutes of GPU time, not a new pretraining run.
