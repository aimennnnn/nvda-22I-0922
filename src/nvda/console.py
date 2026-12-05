"""A small web page at / so the operator can paste the market API details and start
the replay from the browser, without editing .env or restarting anything.

The token is used only to call the market API. It is never shown, logged or returned.
"""
import dataclasses
import os
import threading

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse

from .agent import Agent
from .client import MarketClient
from .config import validate_settings


def start_replay(state: dict, url: str, token: str, session_id: str) -> Agent:
    """Stop the current agent and start a new one in replay mode with these details."""
    old = state["agent"]
    settings = dataclasses.replace(old.s, data_mode="replay", market_api_url=url.rstrip("/"),
                                   market_api_token=token, session_id=session_id)
    validate_settings(settings)
    old.stop_flag.set()
    agent = Agent(settings, client=MarketClient(settings.market_api_url, settings.market_api_token))
    agent._save_status(state="STARTING", finished=False, warmed_up=False)
    state["agent"] = agent
    threading.Thread(target=agent.run_forever, name="agent", daemon=True).start()
    return agent


def register_console(app, state: dict) -> None:
    connect_key = os.getenv("CONNECT_KEY", "")

    @app.get("/", response_class=HTMLResponse)
    def console_page():
        return PAGE

    @app.get("/connection")
    def connection():
        a = state["agent"]
        return {"data_mode": a.s.data_mode, "market_api_url": a.s.market_api_url or None,
                "session_id": a.s.session_id or None, "roll_no": a.s.roll_no,
                "key_required": bool(connect_key)}

    @app.post("/connect")
    async def connect(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"ok": False, "message": "Send JSON."}, status_code=422)
        url = str(body.get("market_api_url", "")).strip()
        token = str(body.get("market_api_token", "")).strip()
        session_id = str(body.get("session_id", "")).strip()
        if connect_key and str(body.get("connect_key", "")) != connect_key:
            return JSONResponse({"ok": False, "message": "Wrong connect key."}, status_code=403)
        if not url.lower().startswith(("http://", "https://")):
            return JSONResponse({"ok": False, "message": "The URL must start with http:// or https://"},
                                status_code=422)
        if url.rstrip("/").endswith("/v1"):
            url = url.rstrip("/")[:-3]                     # the base URL is given without /v1
        if not token or not session_id:
            return JSONResponse({"ok": False, "message": "Token and session ID are both required."},
                                status_code=422)
        try:
            agent = start_replay(state, url, token, session_id)
        except RuntimeError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=422)
        return {"ok": True, "message": "Connected. The agent is now listening for events.",
                "session_id": agent.s.session_id, "market_api_url": agent.s.market_api_url}


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NVDA Market Intelligence</title>
<style>
 body{font-family:system-ui,Segoe UI,Arial,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:24px}
 .wrap{max-width:860px;margin:0 auto}
 h1{font-size:22px;margin:0 0 4px} .sub{color:#94a3b8;margin-bottom:20px}
 .card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:18px;margin-bottom:16px}
 h2{font-size:16px;margin:0 0 12px}
 label{display:block;font-size:13px;color:#cbd5e1;margin:10px 0 4px}
 input{width:100%;box-sizing:border-box;padding:10px;border-radius:6px;border:1px solid #475569;background:#0f172a;color:#e2e8f0;font-size:14px}
 button{margin-top:14px;padding:10px 18px;border:0;border-radius:6px;background:#22c55e;color:#052e16;font-weight:600;font-size:14px;cursor:pointer}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}
 .tile{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:10px}
 .k{font-size:12px;color:#94a3b8} .v{font-size:15px;margin-top:4px;word-break:break-all}
 #msg{margin-top:12px;font-size:14px} .ok{color:#4ade80} .bad{color:#f87171}
 a{color:#7dd3fc} pre{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:10px;overflow:auto;font-size:12px}
</style></head><body><div class="wrap">
<h1>NVDA Market Intelligence</h1>
<div class="sub">Roll no <span id="roll">...</span> &middot; next-day direction service</div>

<div class="card"><h2>Connect to the market API</h2>
 <div class="k">Paste the details and press Connect. The service then polls, predicts and submits by itself.</div>
 <label for="url">Market API base URL</label><input id="url" placeholder="https://example.com">
 <label for="token">Token</label><input id="token" type="password" placeholder="individual token">
 <label for="session">Session ID</label><input id="session" placeholder="session id">
 <div id="keybox" style="display:none"><label for="key">Connect key</label><input id="key" type="password"></div>
 <button id="go">Connect</button><div id="msg"></div>
</div>

<div class="card"><h2>Status</h2><div class="grid">
 <div class="tile"><div class="k">Mode</div><div class="v" id="mode">...</div></div>
 <div class="tile"><div class="k">Connected to</div><div class="v" id="target">...</div></div>
 <div class="tile"><div class="k">Session</div><div class="v" id="sess">...</div></div>
 <div class="tile"><div class="k">Agent state</div><div class="v" id="state">...</div></div>
 <div class="tile"><div class="k">Last action</div><div class="v" id="action">...</div></div>
 <div class="tile"><div class="k">Last event</div><div class="v" id="event">...</div></div>
 <div class="tile"><div class="k">Model</div><div class="v" id="model">...</div></div>
 <div class="tile"><div class="k">Drift detected</div><div class="v" id="drift">...</div></div>
 <div class="tile"><div class="k">Last receipt</div><div class="v" id="receipt">...</div></div>
</div></div>

<div class="card"><h2>Latest prediction</h2><pre id="pred">none yet</pre></div>

<div class="card"><h2>Endpoints</h2>
 <a href="/health">/health</a> &middot; <a href="/ready">/ready</a> &middot;
 <a href="/prediction/latest">/prediction/latest</a> &middot; <a href="/metrics">/metrics</a> &middot;
 <a href="/agent/status">/agent/status</a> &middot; <a href="/docs">/docs</a>
</div></div>
<script>
const $ = id => document.getElementById(id);
const show = (id, v) => { $(id).textContent = (v === null || v === undefined || v === "") ? "-" : v; };
async function get(path){ try{ const r = await fetch(path); return r.ok ? await r.json() : null; }catch(e){ return null; } }
async function refresh(){
  const c = await get("/connection"), s = await get("/agent/status"), p = await get("/prediction/latest");
  if(c){ show("roll", c.roll_no); show("mode", c.data_mode); show("target", c.market_api_url); show("sess", c.session_id);
         $("keybox").style.display = c.key_required ? "block" : "none"; }
  if(s){ show("state", s.state); show("action", s.last_action); show("event", s.last_event_id);
         show("model", s.model_version); show("drift", s.drift_detected ? "YES" : "no"); show("receipt", s.last_receipt_id); }
  $("pred").textContent = p ? JSON.stringify(p, null, 2) : "none yet";
}
$("go").onclick = async () => {
  $("msg").className = ""; $("msg").textContent = "Connecting...";
  try{
    const r = await fetch("/connect", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({market_api_url:$("url").value, market_api_token:$("token").value,
                            session_id:$("session").value, connect_key:$("key").value})});
    const j = await r.json();
    $("msg").className = j.ok ? "ok" : "bad"; $("msg").textContent = j.message;
    if(j.ok){ $("token").value = ""; }
  }catch(e){ $("msg").className = "bad"; $("msg").textContent = "Could not reach the service."; }
  refresh();
};
refresh(); setInterval(refresh, 3000);
</script></body></html>
"""
