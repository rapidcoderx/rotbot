#!/bin/bash
# =============================================================================
# The full run: GPT-2 grade model, trained from scratch, then given the brainrot personality.
#
#   1. tokenizer            (~2 min)
#   2. pretraining, d24     (~1.7-2 h on 8xH100)  <- almost all the cost
#   3. base eval (CORE)     (~5 min)   proves "GPT-2 level"
#   4. general chat SFT     (~10-15 min) -> chatsft_checkpoints/d24      ("before")
#   5. personality SFT      (~5 min)     -> chatsft_checkpoints/brainrot ("after")
#   6. comparison table + chat evals for both
#
# Launch on a blank 8xH100 box, from the repo root, inside screen so an SSH drop doesn't kill it:
#   screen -L -Logfile brainrot_run.log -S run bash runs/brainrot_run.sh
#
# RESUMABLE: every finished stage drops a marker file, and pretraining saves a checkpoint
# every SAVE_EVERY steps. If the machine dies (spot instances can), rerun the same command
# on a machine with the same disk and it continues where it stopped.
#
# Settings you can override, e.g.  NPROC=4 bash runs/brainrot_run.sh
# =============================================================================
set -euo pipefail

NPROC=${NPROC:-}                        # GPUs to use (default: every GPU on the box)
DEPTH=${DEPTH:-24}                      # 24 = GPT-2 grade. 20 = roughly 1/3 to 1/2 the cost, a bit weaker. 12 = cheap test run
DEVICE_BATCH=${DEVICE_BATCH:-16}        # lower to 8 or 4 if you get CUDA out-of-memory
SAVE_EVERY=${SAVE_EVERY:-500}           # pretraining checkpoint interval (resume point)
FP8=${FP8:---fp8}                       # H100/H200 only; set FP8= for A100s
BRAINROT_FILE=${BRAINROT_FILE:-brainrot/data/brainrot.jsonl}
BRAINROT_EPOCHS=${BRAINROT_EPOCHS:-2}   # passes over brainrot.jsonl (which already repeats each hand-written chat 3x). higher = stronger personality, more memorizing
SMOLTALK_KEEP=${SMOLTALK_KEEP:-3000}    # normal chats mixed into the personality stage so it doesn't forget how to talk
WANDB_RUN=${WANDB_RUN:-dummy}           # set to a name after `wandb login` to get live charts
TAG=d${DEPTH}

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"
done_flag() { echo "$NANOCHAT_BASE_DIR/.done_$1"; }
is_done()   { [ -f "$(done_flag "$1")" ]; }
mark_done() { touch "$(done_flag "$1")"; echo ">>> stage '$1' finished at $(date)"; }
stage()     { echo; echo "=============== $1 ($(date +%H:%M:%S)) ==============="; }

# --- preflight --------------------------------------------------------------------
if [ ! -s "$BRAINROT_FILE" ]; then
    echo "missing $BRAINROT_FILE. Build it first (see RUNBOOK.md step 2), then rerun."
    exit 1
fi
N_CONV=$(wc -l < "$BRAINROT_FILE")
echo "personality data: $N_CONV conversations"
[ "$N_CONV" -lt 500 ] && echo "WARNING: under 500 conversations, the personality will be weak. Ctrl-C now to fix, or wait 10s." && sleep 10
GPUS=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
GPUS=${GPUS:-0}
NPROC=${NPROC:-$GPUS}
[ "$NPROC" -ge 1 ] || { echo "no GPUs found"; exit 1; }
echo "GPUs found: $GPUS (using $NPROC)"
if [ "$GPUS" -lt "$NPROC" ]; then
    echo "fewer GPUs than NPROC=$NPROC. Set NPROC=$GPUS."
    exit 1
fi

# --- environment ------------------------------------------------------------------
stage "setup"
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate
[ "$WANDB_RUN" != "dummy" ] && echo "logging to wandb run: $WANDB_RUN"

# --- personality data (in the background, alongside pretraining) ------------------
# With ANTHROPIC_API_KEY set, brainrot/expand.py writes ~4,000 extra chats while the GPUs
# pretrain, so it costs no GPU time. Without a key, the hand-written chats are used alone.
DATA_PID=""
if ! is_done data; then
    if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
        stage "personality data: generating with the Anthropic API in the background (log: brainrot_data.log)"
        uv pip install -q anthropic
        ( cd brainrot && python expand.py && mark_done data ) > "$NANOCHAT_BASE_DIR/brainrot_data.log" 2>&1 &
        DATA_PID=$!
    else
        echo "no ANTHROPIC_API_KEY set: using the hand-written chats only"
        mark_done data
    fi
fi

# --- 1. data + tokenizer ----------------------------------------------------------
if ! is_done tokenizer; then
    stage "1/6 download data + train tokenizer"
    python -m nanochat.dataset -n 8
    python -m nanochat.dataset -n 170 &      # ~170 shards (~17GB) for the full pretraining run
    DL_PID=$!
    python -m scripts.tok_train
    python -m scripts.tok_eval
    wait $DL_PID
    mark_done tokenizer
fi

# --- 2. pretraining ---------------------------------------------------------------
if ! is_done pretrain; then
    stage "2/6 pretraining $TAG (the long one)"
    python -m nanochat.dataset -n 170        # no-op if already downloaded; refills after a restart
    RESUME=""
    CKPT_DIR="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
    if ls "$CKPT_DIR"/model_*.pt &> /dev/null; then
        # newest step that has the model AND every GPU's optimizer shard (a crash mid-save leaves partial files)
        for S in $(ls "$CKPT_DIR"/model_*.pt | sed -E 's/.*model_0*([0-9]+)\.pt/\1/' | sort -rn); do
            P=$(printf %06d "$S")
            if [ -f "$CKPT_DIR/meta_$P.json" ] && [ "$(ls "$CKPT_DIR"/optim_${P}_rank*.pt 2>/dev/null | wc -l)" -eq "$NPROC" ]; then
                echo "resuming pretraining from step $S"
                RESUME="--resume-from-step=$S"
                break
            fi
        done
    fi
    torchrun --standalone --nproc_per_node=$NPROC -m scripts.base_train -- \
        --depth=$DEPTH --target-param-data-ratio=8 --device-batch-size=$DEVICE_BATCH $FP8 \
        --save-every=$SAVE_EVERY --run=$WANDB_RUN $RESUME
    mark_done pretrain
fi

# --- 3. base eval -----------------------------------------------------------------
if ! is_done base_eval; then
    stage "3/6 base model eval (CORE score; GPT-2 is 0.2565)"
    torchrun --standalone --nproc_per_node=$NPROC -m scripts.base_eval -- --device-batch-size=$DEVICE_BATCH \
        2>&1 | tee "$NANOCHAT_BASE_DIR/base_eval.log"
    mark_done base_eval
fi

# --- 4. general chat fine-tune ("before") ----------------------------------------
if ! is_done sft; then
    stage "4/6 general chat fine-tune -> chatsft_checkpoints/$TAG"
    torchrun --standalone --nproc_per_node=$NPROC -m scripts.chat_sft -- \
        --device-batch-size=$DEVICE_BATCH --chatcore-every=-1 --run=$WANDB_RUN
    mark_done sft
fi

# --- 5. personality fine-tune ("after") -------------------------------------------
if ! is_done brainrot; then
    if [ -n "$DATA_PID" ]; then
        echo "waiting for the personality data to finish generating..."
        wait $DATA_PID || echo "WARNING: data generation stopped early (see $NANOCHAT_BASE_DIR/brainrot_data.log). using what was generated."
    fi
    (cd brainrot && python seeds_to_jsonl.py && python filter.py) | tee -a "$NANOCHAT_BASE_DIR/brainrot_data.log"
    stage "5/6 personality fine-tune -> chatsft_checkpoints/brainrot"
    # starts from the general chat model, mostly brainrot data plus a slice of normal chats.
    # 1024-token sequences and a smaller batch give more update steps on this small dataset.
    torchrun --standalone --nproc_per_node=$NPROC -m scripts.chat_sft -- \
        --load-source=sft --model-tag=$TAG --output-tag=brainrot \
        --brainrot-file="$BRAINROT_FILE" --brainrot-epochs=$BRAINROT_EPOCHS \
        --smoltalk-rows=$SMOLTALK_KEEP --mmlu-epochs=0 --gsm8k-epochs=0 \
        --max-seq-len=1024 --device-batch-size=$DEVICE_BATCH --total-batch-size=$((DEVICE_BATCH * 1024 * NPROC)) \
        --init-lr-frac=0.5 --eval-every=20 --eval-tokens=$((DEVICE_BATCH * 1024 * NPROC * 4)) \
        --chatcore-every=-1 --run=${WANDB_RUN}
    mark_done brainrot
fi

# --- 6. comparison + evals --------------------------------------------------------
if ! is_done compare; then
    stage "6/6 before/after comparison and evals"
    python -m scripts.compare_models --models sft:$TAG,sft:brainrot --out comparison.md
    # how much general ability did the personality cost? (multiple choice + math, a few minutes each)
    for M in $TAG brainrot; do
        torchrun --standalone --nproc_per_node=$NPROC -m scripts.chat_eval -- -i sft -g $M -a "ARC-Easy|MMLU|GSM8K" -x 500 \
            2>&1 | tee "$NANOCHAT_BASE_DIR/chat_eval_$M.log"
    done
    mark_done compare
fi

stage "ALL DONE"
echo "checkpoints:   $NANOCHAT_BASE_DIR/chatsft_checkpoints/{$TAG,brainrot}"
echo "comparison:    $(pwd)/comparison.md"
echo "eval logs:     $NANOCHAT_BASE_DIR/*eval*.log"
echo
echo "talk to it:    python -m scripts.chat_web --models sft:brainrot,sft:$TAG"
echo "then download the checkpoints (RUNBOOK.md step 5) BEFORE you shut the machine down."
