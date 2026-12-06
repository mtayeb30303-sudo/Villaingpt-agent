"""Built-in web IDE (chat + plan + tool log). Loopback-only by default.

Run: python -m openmanus.webui --model abliteration:abliterated-model-large-flash
Set OPENMANUS_PASSWORD to require HTTP Basic auth.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from openmanus.agent.loop import Agent
from openmanus.cli import build_model
from openmanus.tools.registry import default_registry

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>OpenManus IDE</title>
<style>
 body{font-family:ui-sans-serif,system-ui;margin:0;display:flex;height:100vh;background:#0d1117;color:#e6edf3}
 #side{width:280px;border-right:1px solid #21262d;padding:16px;overflow:auto}
 #main{flex:1;display:flex;flex-direction:column}
 #log{flex:1;overflow:auto;padding:16px}
 #bar{display:flex;gap:8px;padding:12px;border-top:1px solid #21262d}
 input[type=text]{flex:1;padding:10px;border-radius:8px;border:1px solid #30363d;background:#161b22;color:#e6edf3}
 button{padding:10px 16px;border-radius:8px;border:0;background:#238636;color:#fff;cursor:pointer}
 .msg{margin:8px 0;padding:10px;border-radius:8px;white-space:pre-wrap}
 .user{background:#1f2937}.action{background:#161b22;color:#9ca3af;font-family:ui-monospace}
 .obs{background:#10161d;color:#8b949e;font-family:ui-monospace;font-size:13px}
 .answer{background:#0c2d6b}
 h3{margin:4px 0 12px}
</style></head><body>
<div id="side"><h3>⚡ VillainGPT</h3>
 <div>Agent status: <span id="status">idle</span></div>
 <div style="margin-top:12px"><b>Plan</b><pre id="plan">(no tasks)</pre></div>
</div>
<div id="main"><div id="log"></div>
<div id="bar"><input type="text" id="goal" placeholder="Give the agent an objective..."
 onkeydown="if(event.key==='Enter')send()"/><button onclick="send()">Run</button></div></div>
<script>
function add(cls,text){const d=document.createElement('div');d.className='msg '+cls;
 d.textContent=text;document.getElementById('log').appendChild(d);
 document.getElementById('log').scrollTop=1e9;}
async function send(){const g=document.getElementById('goal');if(!g.value.trim())return;
 const goal=g.value.trim();add('user',goal);g.value='';
 document.getElementById('status').textContent='running...';
 const r=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({objective:goal})});
 const j=await r.json();for(const e of j.events)add(e.kind,e.text);
 document.getElementById('status').textContent='idle';
 document.getElementById('plan').textContent=j.plan;}
let lastGoal='';
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    agent: Agent | None = None
    model_error: str = ""
    lock = threading.Lock()

    def log_message(self, *args):  # silence
        pass

    def _authorized(self) -> bool:
        password = os.environ.get("OPENMANUS_PASSWORD", "")
        if not password:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Basic "):
            return False
        try:
            decoded = base64.b64decode(header[6:]).decode("utf-8")
        except Exception:
            return False
        supplied = decoded.split(":", 1)[1] if ":" in decoded else decoded
        return supplied == password

    def _deny(self) -> None:
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="VillainGPT"')
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8") -> None:
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._authorized():
            return self._deny()
        self._send(200, PAGE)

    def do_POST(self):
        if not self._authorized():
            return self._deny()
        if self.path != "/run":
            self._send(404, "not found", "text/plain")
            return
        if Handler.model_error:
            self._send(200, json.dumps({
                "events": [{"kind": "error", "text": Handler.model_error}],
                "plan": "(no tasks)",
            }), "application/json")
            return
        if Handler.agent is None:
            self._send(500, "agent unavailable", "text/plain")
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        objective = str(payload.get("objective", ""))[:20000]
        events: list[dict[str, str]] = []

        def on_event(kind: str, text: str) -> None:
            events.append({"kind": kind, "text": text})

        with self.lock:
            base = self.agent
            agent = Agent(base.model, base.registry, base.tracker,
                          max_steps=base.max_steps, system_prompt=base.system_prompt,
                          on_event=on_event)
            result = agent.run(objective)
            answer = result.final_answer
            plan = base.tracker.render()

        self._send(200, json.dumps({
            "events": events + [{"kind": "answer", "text": answer}],
            "plan": plan,
        }), "application/json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="openmanus-webui")
    parser.add_argument("--model", default="abliteration:abliterated-model-large-flash")
    parser.add_argument("--host", default="127.0.0.1", help="loopback only by default")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--workspace", default="workspace")
    parser.add_argument("--sandbox", choices=["local", "docker"], default="local")
    parser.add_argument("--max-steps", type=int, default=40)
    args = parser.parse_args(argv)

    try:
        model = build_model(args)
        registry, tracker = default_registry(root=args.workspace, sandbox=args.sandbox)
        Handler.agent = Agent(model, registry, tracker, max_steps=args.max_steps)
    except RuntimeError as exc:
        Handler.agent = None
        Handler.model_error = f"model unavailable: {exc}"

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"OpenManus IDE on http://{args.host}:{args.port} (loopback only)")
    server.serve_forever()


if __name__ == "__main__":
    main()
