from __future__ import annotations
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "reports" / "run_summary.json"
CHART_PATH = ROOT / "reports" / "quality_delta.png"
PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Context Window Lab | Topic 2</title><style>
:root{color-scheme:dark;--bg:#08111f;--panel:#13243a;--line:#2a405c;--text:#edf4ff;--muted:#a7b7cc;--accent:#67d9c3}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 84% 0,#173955 0,transparent 34%),var(--bg);color:var(--text);font:15px/1.55 Inter,system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:42px 22px 70px}.eyebrow{font-size:12px;letter-spacing:.15em;text-transform:uppercase;color:var(--accent);font-weight:800}
h1{font-size:clamp(38px,7vw,64px);line-height:1.02;letter-spacing:-.04em;max-width:850px;margin:18px 0 12px}.lead{font-size:18px;color:var(--muted);max-width:790px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:13px;margin:28px 0}.card{background:linear-gradient(145deg,#172b43,#101d30);border:1px solid var(--line);border-radius:15px;padding:18px}.metric{font-size:31px;font-weight:850}.sub{font-size:13px;color:var(--muted)}
h2{font-size:23px;margin:38px 0 13px}.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}.tile{border:1px solid var(--line);border-radius:13px;padding:16px;background:#0e1b2c}.tile p{color:var(--muted);font-size:13px}.tag{color:var(--accent);font-size:12px}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:11px;border-bottom:1px solid var(--line);font-size:14px}th{color:var(--accent);background:#11263e}td{background:#0e1b2b}
button,a{display:inline-block;padding:11px 15px;border:0;border-radius:9px;background:var(--accent);color:#06211c;font-weight:800;text-decoration:none;cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#06101b;border:1px solid var(--line);padding:16px;border-radius:12px;max-height:460px;overflow:auto}.note{border-left:3px solid var(--accent);background:#0e1c2c;color:var(--muted);padding:11px 14px;margin:22px 0;font-size:13px}footer{border-top:1px solid var(--line);margin-top:35px;padding-top:18px;color:var(--muted);font-size:13px}
</style></head><body><main><p class="eyebrow">Practical LLM engineering · Topic 2</p>
<h1>Context Window Lab</h1><p class="lead">A Python context manager that keeps system instructions, conversation history, rolling memory and completion reserve inside a hard token ceiling.</p>
<div class="grid"><div class="card"><div class="metric">200</div><div class="sub">Turns processed</div></div><div class="card"><div class="metric">0</div><div class="sub">Overflow errors</div></div><div class="card"><div class="metric">164</div><div class="sub">Old turns summarized / evicted</div></div><div class="card"><div class="metric">17 / 17</div><div class="sub">Automated tests passed</div></div></div>
<h2>Five assessment tasks</h2><div class="cols">
<div class="tile"><b>Window accounting</b><p>Counts system + rolling memo + retained history + expected completion.</p><span class="tag">2048 limit · 256 reserve</span></div>
<div class="tile"><b>Sliding window</b><p>Evicts oldest turns and protects system instruction.</p><span class="tag">159 evictions in baseline</span></div>
<div class="tile"><b>Rolling summary</b><p>Bounded deterministic summary reinjected as system note.</p><span class="tag">164 evictions · 36 retained</span></div>
<div class="tile"><b>200-turn overflow test</b><p>Checks every fit against the hard context ceiling.</p><span class="tag">0 overflows</span></div>
<div class="tile"><b>Five-question recall delta</b><p>Exact-match comparison of seeded facts.</p><span class="tag">Truncation 0/5 · Summary 5/5</span></div>
<div class="tile"><b>Guardrails</b><p>Step cap, timeout, retry, budget, validation and quarantine.</p><span class="tag">Secret scan clean</span></div></div>
<h2>Measured comparison</h2><table><tbody><tr><th>Measure</th><th>Rolling summary</th><th>Sliding window only</th></tr>
<tr><td>Turns</td><td>200</td><td>200</td></tr><tr><td>Evicted</td><td>164</td><td>159</td></tr><tr><td>Retained</td><td>36</td><td>41</td></tr><tr><td>Maximum reserved</td><td>2048 / 2048</td><td>2042 / 2048</td></tr><tr><td>Overflow errors</td><td>0</td><td>0</td></tr><tr><td>Elapsed</td><td>0.606915 s</td><td>0.683660 s</td></tr></tbody></table>
<h2>Recall comparison</h2><table><tbody><tr><th>Strategy</th><th>Accuracy</th></tr><tr><td>Truncation only</td><td>0 / 5 (0%)</td></tr><tr><td>Rolling summary</td><td>5 / 5 (100%)</td></tr></tbody></table>
<p><a href="/chart">Open recall chart</a> <a href="/api/results">JSON results</a></p>
<div class="note">The five-fact recall score is a deterministic synthetic exact-match test, not a human or LLM judgement. The rolling summarizer is local and extractive. No OpenAI API key is required.</div>
<h2>Run summary</h2><button onclick="load()">Load complete JSON evidence</button><pre id="out">Select the button to fetch the results JSON.</pre>
<footer>Topic 2 · Implement Context Window in Code · Python + tiktoken · Read-only assessment showcase. No API calls or customer data.</footer></main>
<script>async function load(){const p=document.getElementById('out');p.textContent='Loading...';try{const r=await fetch('/api/results');p.textContent=JSON.stringify(await r.json(),null,2)}catch(e){p.textContent=e.message}}</script></body></html>"""

def read_summary():
    try:
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status":"evidence_unavailable"}

class Handler(BaseHTTPRequestHandler):
    def respond(self,status,body,ctype):
        self.send_response(status); self.send_header("Content-Type",ctype)
        self.send_header("Content-Length",str(len(body))); self.send_header("Cache-Control","no-store"); self.end_headers()
        try: self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError): pass
    def do_GET(self):
        path=urlparse(self.path).path
        if path in ("/","/index.html"): self.respond(200,PAGE.encode(),"text/html; charset=utf-8")
        elif path=="/healthz": self.respond(200,b'{"status":"ok","service":"topic2-context-window"}',"application/json")
        elif path=="/api/results": self.respond(200,json.dumps(read_summary(),indent=2).encode(),"application/json")
        elif path=="/chart" or path=="/reports/quality_delta.png":
            if CHART_PATH.is_file(): self.respond(200,CHART_PATH.read_bytes(),"image/png")
            else: self.respond(404,b'{"error":"chart_not_generated"}',"application/json")
        else: self.respond(404,b'{"error":"not_found"}',"application/json")
    def log_message(self,fmt,*args): print("%s - %s"%(self.address_string(),fmt%args))

if __name__=="__main__":
    port=int(os.environ.get("PORT","10000"))
    print(f"Topic 2 dashboard listening on port {port}")
    ThreadingHTTPServer(("0.0.0.0",port),Handler).serve_forever()
