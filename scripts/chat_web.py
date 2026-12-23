"""
A small chat website for your model. No extra packages needed.

On the GPU machine, after training:
    python -m scripts.chat_web                                   # brainrot model only
    python -m scripts.chat_web --models sft:brainrot,sft:d24     # side-by-side: personality vs normal

Then open http://localhost:8000 (on a rented box, forward the port first:
    ssh -L 8000:localhost:8000 <user>@<gpu-ip>      and open http://localhost:8000 on your laptop)

It also runs on a laptop CPU if you copy the checkpoint over (slower, but fine for a demo):
    python -m scripts.chat_web --device-type cpu
"""
import argparse
import json
import os
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from nanochat.common import autodetect_device_type, compute_init
from nanochat.chatting import ChatModel

parser = argparse.ArgumentParser()
parser.add_argument("--models", type=str, default="sft:brainrot", help="comma-separated source:tag specs, shown left to right")
parser.add_argument("--host", type=str, default="127.0.0.1", help="use 0.0.0.0 to listen on all interfaces")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--device-type", type=str, default="", choices=["", "cuda", "cpu", "mps"])
parser.add_argument("--name", type=str, default="", help="bot name shown in the page title (default: from brainrot/config.json)")
parser.add_argument("--key", type=str, default=os.environ.get("ROTBOT_KEY", ""), help="if set, every request needs ?key=<this> (use on a public machine)")
parser.add_argument("--download", type=str, default="", help="file served at /download (e.g. the packaged models)")
args = parser.parse_args()

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
_, _, _, _, device = compute_init(device_type)
models = {}
for spec in args.models.split(","):
    print(f"loading {spec} ...")
    models[spec] = ChatModel(spec.strip(), device)
gen_lock = Lock()  # one generation at a time keeps GPU memory predictable

name = args.name
if not name:
    try:
        with open(os.path.join(os.path.dirname(__file__), "..", "brainrot", "config.json")) as f:
            name = json.load(f)["name"]
    except Exception:
        name = "nanochat"

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__NAME__</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#262b36;--text:#e8eaf0;--muted:#8b93a7;--me:#3b5bdb;--bot:#222733;--accent:#a3e635}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;height:100vh;display:flex;flex-direction:column}
header{padding:14px 20px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:baseline}
header h1{font-size:18px;margin:0}header span{color:var(--muted);font-size:13px}
header button{margin-left:auto;background:none;border:1px solid var(--line);color:var(--muted);border-radius:8px;padding:4px 10px;cursor:pointer}
#cols{flex:1;display:grid;grid-template-columns:repeat(var(--n),1fr);min-height:0}
.col{display:flex;flex-direction:column;min-height:0;border-right:1px solid var(--line)}.col:last-child{border-right:0}
.col h2{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--accent);margin:0;padding:10px 16px;border-bottom:1px solid var(--line)}
.log{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:10px}
.msg{max-width:80%;padding:9px 13px;border-radius:14px;white-space:pre-wrap;word-wrap:break-word}
.user{align-self:flex-end;background:var(--me)}.assistant{align-self:flex-start;background:var(--bot)}
.thinking{color:var(--muted);font-style:italic}
form{display:flex;gap:8px;padding:14px 20px;border-top:1px solid var(--line);background:var(--panel)}
input{flex:1;background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:11px 14px;font:inherit}
form button{background:var(--accent);color:#111;border:0;border-radius:10px;padding:0 18px;font-weight:600;cursor:pointer}
form button:disabled{opacity:.5}
</style></head><body>
<header><h1>__NAME__</h1>__DL__<span>a small language model, trained from scratch. it makes things up, double check anything important.</span><button id="clear">new chat</button></header>
<div id="cols"></div>
<form id="f"><input id="q" placeholder="say something..." autocomplete="off" autofocus><button id="send">send</button></form>
<script>
const MODELS = __MODELS__;
const cols = document.getElementById('cols'); cols.style.setProperty('--n', MODELS.length);
const state = {};
for (const m of MODELS) {
  const c = document.createElement('div'); c.className = 'col';
  if (MODELS.length > 1) { const h = document.createElement('h2'); h.textContent = m.includes('brainrot') ? 'after: personality (' + m + ')' : 'before: normal chat (' + m + ')'; c.appendChild(h); }
  const log = document.createElement('div'); log.className = 'log'; c.appendChild(log); cols.appendChild(c);
  state[m] = {log, messages: []};
}
function add(m, role, text, cls) {
  const d = document.createElement('div'); d.className = 'msg ' + role + (cls ? ' ' + cls : ''); d.textContent = text;
  state[m].log.appendChild(d); state[m].log.scrollTop = 1e9; return d;
}
document.getElementById('clear').onclick = () => { for (const m of MODELS) { state[m].messages = []; state[m].log.innerHTML = ''; } };
document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault(); const q = document.getElementById('q'); const text = q.value.trim(); if (!text) return;
  q.value = ''; const btn = document.getElementById('send'); btn.disabled = true;
  for (const m of MODELS) {
    state[m].messages.push({role: 'user', content: text}); add(m, 'user', text);
    const bubble = add(m, 'assistant', 'thinking...', 'thinking');
    try {
      const r = await fetch('/api/chat' + location.search, {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({model: m, messages: state[m].messages})});
      const data = await r.json(); if (!r.ok) throw new Error(data.error || r.status);
      bubble.textContent = data.reply; bubble.classList.remove('thinking');
      state[m].messages.push({role: 'assistant', content: data.reply});
    } catch (err) { bubble.textContent = 'error: ' + err.message; state[m].messages.pop(); }
  }
  btn.disabled = false; q.focus();
};
</script></body></html>"""
dl_link = '<a href="/download' + (f"?key={args.key}" if args.key else "") + '" style="color:var(--accent);font-size:13px">download models</a>' if args.download else ""
PAGE = PAGE.replace("__DL__", dl_link).replace("__NAME__", name).replace("__MODELS__", json.dumps(list(models)))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        if not args.key:
            return True
        if parse_qs(urlparse(self.path).query).get("key", [""])[0] == args.key:
            return True
        self._send(403, "add ?key=... to the address", "text/plain")
        return False

    def do_GET(self):
        if not self._authorized():
            return
        path = urlparse(self.path).path
        if path == "/download" and args.download and os.path.exists(args.download):
            size = os.path.getsize(args.download)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-tar")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(args.download)}"')
            self.end_headers()
            with open(args.download, "rb") as f:
                while chunk := f.read(8 << 20):
                    self.wfile.write(chunk)
            return
        if path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif path == "/health":
            self._send(200, json.dumps({"ok": True, "models": list(models)}))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if not self._authorized():
            return
        if urlparse(self.path).path != "/api/chat":
            return self._send(404, json.dumps({"error": "not found"}))
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            spec = req.get("model") or next(iter(models))
            msgs = req["messages"][-20:]
            if spec not in models:
                return self._send(400, json.dumps({"error": f"unknown model {spec}"}))
            msgs = [{"role": m["role"], "content": str(m["content"])[:2000]} for m in msgs]
            while msgs and msgs[0]["role"] != "user":
                msgs = msgs[1:]
            with gen_lock:
                text = models[spec].reply(msgs, temperature=float(req.get("temperature", 0.7)))
            self._send(200, json.dumps({"reply": text}))
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)}))

    def log_message(self, fmt, *a):
        pass


print(f"chat page: http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
