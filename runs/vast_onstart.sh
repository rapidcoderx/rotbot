#!/bin/bash
# =============================================================================
# Vast.ai "on-start script": runs every time the rented machine boots, including
# after an interruption, so the whole run needs no terminal at all.
#
# In the Vast template, set the on-start script to:
#   curl -fsSL https://raw.githubusercontent.com/rapidcoderx/rotbot/main/runs/vast_onstart.sh | bash
# and the environment variables:
#   ROTBOT_KEY  a random password for the status/chat page
#   ROTBOT_DPH  the machine's $/hour (only used to show cost so far)
# and open port 8000 (docker option: -p 8000:8000).
#
# Then open http://<instance ip>:<mapped port for 8000>/?key=<ROTBOT_KEY>
#   while training: a progress page
#   when finished:  the chat page, plus /download?key=... for the trained models
# =============================================================================
REPO=${ROTBOT_REPO:-https://github.com/rapidcoderx/rotbot.git}
DIR=/root/rotbot
export NANOCHAT_BASE_DIR=/root/.cache/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"

command -v git > /dev/null || (apt-get update -y && apt-get install -y git)
[ -d "$DIR/.git" ] || git clone --depth 1 "$REPO" "$DIR"
cd "$DIR"

# already running (on-start can fire more than once)? then leave it alone
pgrep -f "runs/brainrot_run.sh" > /dev/null && exit 0

nohup bash -c '
  # progress page right away, using the system python (no venv needed)
  python3 -m scripts.status_server --log brainrot_run.log --port 8000 >> status_server.log 2>&1 &
  STATUS_PID=$!
  bash runs/brainrot_run.sh >> brainrot_run.log 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    echo "!!! run stopped with an error (exit $RC). the progress page shows the last lines. reboot the instance to resume." >> brainrot_run.log
    exit $RC
  fi
  bash runs/package_models.sh >> brainrot_run.log 2>&1
  kill $STATUS_PID 2>/dev/null; sleep 2
  source .venv/bin/activate
  python -m scripts.chat_web --models sft:brainrot,sft:d24 --host 0.0.0.0 --port 8000 \
      --download "$NANOCHAT_BASE_DIR/rotbot_models.tar" >> chat_web.log 2>&1
' > /dev/null 2>&1 &
echo "rotbot started in the background. progress: port 8000 with ?key=..."
