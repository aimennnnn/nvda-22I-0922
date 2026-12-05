"""A small web page at / so the operator can paste the market API details and start
the replay from the browser, without editing .env or restarting anything.

The token is used only to call the market API. It is never shown, logged or returned.
"""
import dataclasses
import os
import threading
import time
import uuid

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse

from . import alerts
from .agent import Agent
from .client import MarketClient
from .config import validate_settings
from .data import load_csv_bars
from .mock import LocalClient, MockMarket, apply_shift
from .registry import now_utc


def start_replay(state: dict, url: str, token: str, session_id: str) -> Agent:
    """Stop the current agent and start a new one in replay mode with these details."""
    old = state["agent"]
    settings = dataclasses.replace(old.s, data_mode="replay", market_api_url=url.rstrip("/"),
                                   market_api_token=token, session_id=session_id)
    validate_settings(settings)
    old.stop_flag.set()
    alerts.clear()                                   # alerts on the page belong to this session
    agent = Agent(settings, client=MarketClient(settings.market_api_url, settings.market_api_token))
    agent._save_status(state="STARTING", finished=False, warmed_up=False,
                       events_handled=0, last_event_time_utc=None)
    state["agent"] = agent
    threading.Thread(target=agent.run_forever, name="agent", daemon=True).start()
    return agent


def start_demo(state: dict, event_seconds: float = 10.0, start_delay: float = 45.0,
               poll_seconds: float = 2.0) -> Agent:
    """Run the practice market inside this process, so drift, alerts and retraining can be
    watched on the page without any outside API. It replays the last days of the practice
    data one by one, with two broken days and a sudden market change put in on purpose."""
    old = state["agent"]
    bars = load_csv_bars(old.s.dataset_path)
    warmup = len(bars) - 39
    if warmup < 400:
        raise RuntimeError("The practice data is too short to run the demo.")
    bars = apply_shift(bars, warmup + 4, 3.0)                 # the market changes from day 5
    session_id = "demo-" + uuid.uuid4().hex[:6]
    market = MockMarket(bars, warmup=warmup, session_id=session_id, token="demo",
                        roll_no=old.s.roll_no, window_seconds=event_seconds * 0.8,
                        poll_seconds=poll_seconds)
    market.faults[3] = "null_close"
    market.faults[7] = "duplicate_date"
    settings = dataclasses.replace(old.s, data_mode="replay", market_api_token="demo",
                                   market_api_url="built-in practice market",
                                   session_id=session_id)
    validate_settings(settings)
    old.stop_flag.set()
    alerts.clear()
    agent = Agent(settings, client=LocalClient(market, "demo"))
    agent._save_status(state="STARTING", finished=False, warmed_up=False,
                       events_handled=0, last_event_time_utc=None)
    state["agent"] = agent
    threading.Thread(target=agent.run_forever, name="agent", daemon=True).start()

    def release_days():
        if agent.stop_flag.wait(start_delay):
            return
        while not agent.stop_flag.is_set() and market.advance():
            time.sleep(event_seconds * 0.8)
            market.close()
            time.sleep(event_seconds * 0.2)
        market.finish()

    threading.Thread(target=release_days, name="demo-market", daemon=True).start()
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

    @app.post("/demo")
    async def demo(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = {}
        if connect_key and str(body.get("connect_key", "")) != connect_key:
            return JSONResponse({"ok": False, "message": "Wrong connect key."}, status_code=403)
        try:
            agent = start_demo(state)
        except RuntimeError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=422)
        return {"ok": True, "session_id": agent.s.session_id,
                "message": "Demo started. The first day arrives in about 45 seconds, then one "
                           "every 10 seconds. Watch Alerts: bad data on days 3 and 7, then "
                           "drift and retraining."}

    @app.get("/activity")
    def activity():
        """When things last happened, so the page can tell the user what to expect."""
        a = state["agent"]
        st = a.status
        return {"server_time_utc": now_utc(), "state": st.get("state"),
                "last_event_time_utc": st.get("last_event_time_utc"),
                "events_handled": int(st.get("events_handled") or 0),
                "poll_seconds": float(getattr(a, "poll_wait", a.s.poll_seconds))}

    @app.get("/alerts")
    def recent_alerts():
        return {"alerts": alerts.recent()}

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
 .alert{display:flex;gap:10px;align-items:flex-start;padding:8px 10px;border-radius:8px;background:#0f172a;border:1px solid #334155;margin-bottom:6px;font-size:14px}
 .dot{width:10px;height:10px;border-radius:50%;margin-top:5px;flex:none}
 .critical .dot{background:#ef4444} .warning .dot{background:#f59e0b} .info .dot{background:#38bdf8} .okay .dot{background:#22c55e}
 .when{color:#94a3b8;font-size:12px;white-space:nowrap} .badge{background:#334155;border-radius:10px;padding:0 7px;font-size:12px;margin-left:6px}
 .live{font-size:13px;color:#94a3b8;margin:-12px 0 16px} .pulse{display:inline-block;width:8px;height:8px;border-radius:50%;background:#22c55e;margin-right:6px;animation:p 1.5s infinite}
 @keyframes p{0%{opacity:1}50%{opacity:.3}100%{opacity:1}}
 #now{font-size:15px;line-height:1.5} ul.guide{margin:10px 0 0;padding-left:18px;color:#cbd5e1;font-size:13px;line-height:1.6}
 #banner{display:none;padding:10px 14px;border-radius:8px;margin-bottom:16px;font-weight:600;background:#7f1d1d;border:1px solid #ef4444}
 a{color:#7dd3fc} pre{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:10px;overflow:auto;font-size:12px}
</style></head><body><div class="wrap">
<h1>NVDA Market Intelligence</h1>
<div class="sub">Roll no <span id="roll">...</span> &middot; next-day direction service</div>

<div class="live"><span class="pulse"></span>This page updates by itself every 3 seconds. No need to refresh. Last updated <span id="updated">-</span></div>
<div id="banner"></div>

<div class="card"><h2>What is happening now</h2>
 <div id="now">...</div>
 <ul class="guide">
  <li><b>Status</b> shows what the service is doing right now. <b>Last event</b> changes each time a new day arrives.</li>
  <li><b>Alerts</b> lists anything unusual, with the time it happened: bad data, drift, retraining, a failed submission.</li>
  <li><b>Latest prediction</b> is the newest answer the service gave.</li>
 </ul>
</div>

<div class="card"><h2>Connect to the market API</h2>
 <div class="k">Paste the details and press Connect. The service then polls, predicts and submits by itself.</div>
 <label for="url">Market API base URL</label><input id="url" placeholder="https://example.com">
 <label for="token">Token</label><input id="token" type="password" placeholder="individual token">
 <label for="session">Session ID</label><input id="session" placeholder="session id">
 <div id="keybox" style="display:none"><label for="key">Connect key</label><input id="key" type="password"></div>
 <button id="go">Connect</button><div id="msg"></div>
</div>

<div class="card"><h2>Try it without a market API</h2>
 <div class="k">Runs a practice market inside this service: 38 days, one every 10 seconds (about 7 minutes). Days 3 and 7 are broken on purpose, and the market changes suddenly from day 5, so you can watch the service skip bad data, detect drift, retrain and deploy or reject the new model by itself.</div>
 <button id="demo" style="background:#38bdf8;color:#082f49">Run the drift demo</button><div id="demomsg" style="margin-top:12px;font-size:14px"></div>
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

<div class="card"><h2>Alerts</h2>
 <div class="k" style="margin-bottom:10px">Things the service noticed or did by itself: bad data, drift, retraining, a new or rejected model, failed submissions. Newest first.</div>
 <div id="alerts"><div class="k">No alerts yet.</div></div>
</div>

<div class="card"><h2>Latest prediction</h2><pre id="pred">none yet</pre></div>

<div class="card"><h2>Endpoints</h2>
 <a href="/health">/health</a> &middot; <a href="/ready">/ready</a> &middot;
 <a href="/prediction/latest">/prediction/latest</a> &middot; <a href="/metrics">/metrics</a> &middot;
 <a href="/agent/status">/agent/status</a> &middot; <a href="/alerts">/alerts</a> &middot; <a href="/docs">/docs</a>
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
  const a = await get("/alerts");
  if(a){ drawAlerts(a.alerts); }
  const act = await get("/activity");
  if(act && c){ $("now").textContent = explain(c, act); }
  $("updated").textContent = new Date().toLocaleTimeString();
}
function ago(iso, nowIso){
  const s = Math.max(0, Math.round((new Date(nowIso) - new Date(iso)) / 1000));
  return s < 60 ? s + " seconds ago" : Math.round(s / 60) + " minutes ago";
}
function explain(c, act){
  const n = Math.max(1, Math.round(act.poll_seconds));
  const every = "It checks the market API every " + (n === 1 ? "second" : n + " seconds") + " by itself, so nothing needs to be clicked.";
  const days = act.events_handled + (act.events_handled === 1 ? " day" : " days") + " handled so far";
  const last = act.last_event_time_utc ? "The last new day arrived at " + new Date(act.last_event_time_utc).toLocaleTimeString() + " (" + ago(act.last_event_time_utc, act.server_time_utc) + ")." : "";
  if(c.data_mode !== "replay"){ return "Not connected to a market API. The prediction below comes from the practice data, so it will not change. To go live, paste the details in the form below and press Connect."; }
  if(act.state === "CONFIG_ERROR"){ return "The market API did not accept the details (wrong token or session ID). Paste them again in the form below."; }
  if(act.state === "FINISHED"){ return "The session has finished: " + days.replace(" so far", "") + ". No more days will arrive."; }
  if(!act.events_handled){ return "Connected. Waiting for the market API to release the first day. " + every + " When a day arrives, Last event changes and a prediction is sent."; }
  if(act.state === "SUBMIT_FAILED"){ return "Live: " + days + ". The last submission failed, and the service retries it by itself. " + last; }
  return "Live: " + days + ". " + last + " " + every;
}
function drawAlerts(list){
  const box = $("alerts"); box.textContent = "";
  if(!list.length){ const e = document.createElement("div"); e.className = "k"; e.textContent = "No alerts yet."; box.appendChild(e); }
  for(const x of list){
    const row = document.createElement("div"); row.className = "alert " + (x.level === "ok" ? "okay" : x.level);
    const dot = document.createElement("div"); dot.className = "dot";
    const body = document.createElement("div"); body.style.flex = "1"; body.textContent = x.message + (x.event_id ? " [" + x.event_id + "]" : "");
    if(x.count > 1){ const b = document.createElement("span"); b.className = "badge"; b.textContent = "x" + x.count; body.appendChild(b); }
    const when = document.createElement("div"); when.className = "when"; when.textContent = new Date(x.time_utc).toLocaleTimeString();
    row.append(dot, body, when); box.appendChild(row);
  }
  const top = list.find(x => x.level === "critical" || x.level === "warning");
  const newest = list[0];
  const banner = $("banner");
  if(newest && top === newest){ banner.style.display = "block"; banner.textContent = "Alert: " + newest.message; }
  else { banner.style.display = "none"; }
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
$("demo").onclick = async () => {
  $("demomsg").className = ""; $("demomsg").textContent = "Starting...";
  try{
    const r = await fetch("/demo", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({connect_key:$("key").value})});
    const j = await r.json();
    $("demomsg").className = j.ok ? "ok" : "bad"; $("demomsg").textContent = j.message;
  }catch(e){ $("demomsg").className = "bad"; $("demomsg").textContent = "Could not reach the service."; }
  refresh();
};
refresh(); setInterval(refresh, 3000);
</script></body></html>
"""
