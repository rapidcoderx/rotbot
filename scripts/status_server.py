"""
Progress page for the training run, so you can watch it from a browser instead of SSH.
Started automatically by runs/vast_onstart.sh; replaced by the chat page when training ends.

    python -m scripts.status_server --log brainrot_run.log --port 8000 --key SECRET

Shows the current stage, elapsed time, estimated cost so far (if ROTBOT_DPH is set,
dollars per hour), and the last lines of the log. Refreshes every 20 seconds.
"""
import argparse
import html
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

parser = argparse.ArgumentParser()
parser.add_argument("--log", default="brainrot_run.log")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--key", default=os.environ.get("ROTBOT_KEY", ""))
parser.add_argument("--dph", type=float, default=float(os.environ.get("ROTBOT_DPH", "0") or 0))
args = parser.parse_args()

BASE = os.environ.get("NANOCHAT_BASE_DIR", os.path.expanduser("~/.cache/nanochat"))
STAGES = [("tokenizer", "1. data + tokenizer"), ("pretrain", "2. pretraining (the long one)"),
          ("base_eval", "3. base eval (CORE)"), ("sft", "4. chat fine-tune"),
          ("brainrot", "5. personality fine-tune"), ("compare", "6. comparison + evals")]
STARTED = time.time()


def page():
    done = [os.path.exists(os.path.join(BASE, f".done_{k}")) for k, _ in STAGES]
    rows = []
    current_marked = False
    for (k, label), d in zip(STAGES, done):
        if d:
            state = "done"
        elif not current_marked:
            state, current_marked = "running", True
        else:
            state = "waiting"
        rows.append(f'<li class="{state}">{html.escape(label)} <b>{state}</b></li>')
    try:
        with open(args.log, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 20000))
            tail = f.read().decode("utf-8", "replace").replace("\r", "\n").splitlines()[-60:]
    except FileNotFoundError:
        tail = ["(log not created yet)"]
    data_log = os.path.join(BASE, "brainrot_data.log")
    if os.path.exists(os.path.join(BASE, ".done_data")):
        data_state = "done"
    elif os.path.exists(data_log):
        with open(data_log, errors="replace") as f:
            lines = [l.strip() for l in f.read().splitlines() if l.strip()]
        data_state = "running: " + (lines[-1][:120] if lines else "starting")
    else:
        data_state = "waiting"
    rows.insert(1, f'<li class="{"done" if data_state == "done" else "running"}">personality data (background) <b>{html.escape(data_state)}</b></li>')
    hours = (time.time() - STARTED) / 3600
    cost = f" · about ${hours * args.dph:.2f} spent since this page started" if args.dph else ""
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>rotbot training</title>
<style>body{{background:#0f1115;color:#e8eaf0;font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:30px auto;padding:0 16px}}
h1{{font-size:20px}}ul{{list-style:none;padding:0}}li{{padding:4px 0}}li b{{font-size:12px;text-transform:uppercase;margin-left:8px}}
.done b{{color:#a3e635}}.running b{{color:#fbbf24}}.waiting b{{color:#6b7280}}
pre{{background:#171a21;border:1px solid #262b36;border-radius:8px;padding:12px;overflow-x:auto;font-size:12px;white-space:pre-wrap}}
.muted{{color:#8b93a7;font-size:13px}}</style></head><body>
<h1>rotbot is training</h1><p class="muted">running {hours:.2f} h{cost}. this page refreshes every 20 s.
when everything is done, this page turns into the chat page.</p>
<ul>{''.join(rows)}</ul><pre>{html.escape(chr(10).join(tail))}</pre></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        q = parse_qs(urlparse(self.path).query)
        if args.key and q.get("key", [""])[0] != args.key:
            body, code = b"add ?key=... to the address", 403
        else:
            body, code = page().encode(), 200
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("0.0.0.0", args.port), H).serve_forever()
