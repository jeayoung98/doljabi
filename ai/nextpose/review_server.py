"""Browser UI for reviewing the stance corpus: shows each review sheet, click 맞음/틀림 per limb (or type the right hold),
every answer is written straight into stance/review/stances_review.csv. One button re-runs stance_corpus.py.
usage: review_server.py <analysis_dir> [--port 8765]   then open http://localhost:8765  (review.bat does both)
keys: q w e r = LH RH LF RF 맞음 | a s d f = 틀림 (then type the hold, Enter) | → / ← next, previous | n = next unreviewed
"""
import sys, os, csv, json, argparse, subprocess, webbrowser, threading, glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer   # threading: Chrome keeps idle preconnects open, which stalls a single-threaded server
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review_sheets import FIELDS, LIMBS

ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--port", type=int, default=8765); a = ap.parse_args()
A = os.path.abspath(a.analysis_dir); REV = os.path.join(A, "stance", "review"); CSV = os.path.join(REV, "stances_review.csv")
LOCK = threading.Lock()


def load():
    return list(csv.DictReader(open(CSV, encoding="utf-8-sig")))


def save(rows):
    tmp = CSV + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    os.replace(tmp, CSV)


def routes():
    out = {}
    for p in glob.glob(os.path.join(A, "holdmaps", "G*.json")):
        hm = json.load(open(p, encoding="utf-8"))
        out[hm["problem"]] = [h["id"] for h in hm["holds"] if h.get("is_route") or h.get("kind") == "volume"]
    return out


HTML = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>자세 검수</title>
<style>
body{margin:0;background:#15181b;color:#e8e8e8;font:15px system-ui,"Malgun Gothic",sans-serif;display:flex;height:100vh}
#left{flex:1;display:flex;align-items:center;justify-content:center;background:#0c0e10;min-width:0}
#left img{max-width:100%;max-height:100vh;object-fit:contain}
#right{width:420px;padding:16px;display:flex;flex-direction:column;gap:12px;overflow:auto}
h2{margin:0;font-size:16px;font-weight:600}.muted{color:#9aa}
.limb{display:grid;grid-template-columns:34px 1fr auto auto;gap:6px;align-items:center;padding:8px;border-radius:6px;background:#1e2226}
.limb.y{background:#1c3a24}.limb.n{background:#4a1f1f}
.tag{font-weight:700}.LH{color:#ff6b6b}.RH{color:#ffb347}.LF{color:#5dade2}.RF{color:#7fe3ff}
button{font:inherit;padding:6px 10px;border:1px solid #444;border-radius:5px;background:#2a2f34;color:#eee;cursor:pointer}
button.on{background:#3a7bd5;border-color:#3a7bd5}button.big{padding:10px 14px}
input{font:inherit;padding:6px;border:1px solid #444;border-radius:5px;background:#111;color:#eee;width:110px}
.nav{display:flex;gap:8px;flex-wrap:wrap}.bar{height:6px;background:#2a2f34;border-radius:3px}.bar div{height:100%;background:#3a7bd5;border-radius:3px}
pre{background:#0c0e10;padding:8px;border-radius:5px;white-space:pre-wrap;font-size:12px;max-height:160px;overflow:auto}
kbd{background:#2a2f34;border:1px solid #555;border-radius:3px;padding:0 4px;font-size:12px}
</style></head><body>
<div id="left"><img id="img"></div>
<div id="right">
 <div><h2 id="title">…</h2><div class="muted" id="sub"></div></div>
 <div class="bar"><div id="prog" style="width:0"></div></div><div class="muted" id="count"></div>
 <div id="limbs"></div>
 <div class="nav"><button onclick="go(-1)">← 이전</button><button class="on" onclick="go(1)">다음 →</button><button onclick="nextUnreviewed()">다음 미검수 (n)</button><button id="rawbtn" onclick="raw=!raw;render()">원본 사진 (space)</button>
  <input id="jump" placeholder="번호로 이동" style="width:110px" onkeydown="if(event.key==='Enter'){const k=rows.findIndex(r=>+r.no===+this.value); if(k>=0){i=k;render();} this.value='';this.blur();}">
  <label><input type="checkbox" id="onlyUn" style="width:auto" onchange="render()"> 미검수만 세기</label></div>
 <div><input id="note" placeholder="메모" style="width:100%" onchange="setField('note',this.value)"></div>
 <div class="nav"><button onclick="applyCorpus()">코퍼스에 반영 (stance_corpus.py 실행)</button></div><pre id="out" class="muted">답은 누를 때마다 stances_review.csv 에 저장돼요.
<kbd>q</kbd><kbd>w</kbd><kbd>e</kbd><kbd>r</kbd> 맞음 · <kbd>a</kbd><kbd>s</kbd><kbd>d</kbd><kbd>f</kbd> 틀림 · <kbd>→</kbd><kbd>←</kbd> 이동 · <kbd>n</kbd> 다음 미검수 · <kbd>space</kbd> 원본/표시 전환
틀림이면 맞는 홀드 번호(H42)를 치고 Enter. 아무 홀드에도 없으면 - </pre>
</div>
<script>
const LIMBS=["LH","RH","LF","RF"], KEY_Y={q:0,w:1,e:2,r:3}, KEY_N={a:0,s:1,d:2,f:3};
let rows=[], routes={}, i=0, raw=false;
const reviewed=r=>LIMBS.some(l=>r[l+"_ok"]), done=r=>LIMBS.every(l=>r[l+"_ok"]);
async function init(){const d=await (await fetch("/data")).json(); rows=d.rows; routes=d.routes; i=rows.findIndex(r=>!done(r)); if(i<0)i=0; render();}
function render(){const r=rows[i]; document.getElementById("img").src="/img/"+r.no+(raw?"_raw":"")+".jpg"; document.getElementById("rawbtn").className=raw?"on":"";
 document.getElementById("title").textContent=`#${r.no}  ${r.video}  ${r.problem}  ${r.person}`;
 document.getElementById("sub").textContent=`${r.t0}–${r.t1}s · 확정 ${r.known}/4`;
 const nd=rows.filter(done).length; document.getElementById("prog").style.width=(100*nd/rows.length)+"%";
 document.getElementById("count").textContent=`${i+1} / ${rows.length} · 검수 완료 ${nd} · 일부 ${rows.filter(r=>reviewed(r)&&!done(r)).length}`;
 const opts=(routes[r.problem]||[]).map(h=>`<option value="${h.split("-").pop()}">`).join("");
 document.getElementById("limbs").innerHTML=LIMBS.map((l,k)=>{const ok=r[l+"_ok"]; return `<div class="limb ${ok}">
  <span class="tag ${l}">${l}</span><span>${r[l]?r[l].split("-").pop():"<span class=muted>? 배정 없음</span>"}${ok==="n"?` → <b>${r[l+"_fix"]||"…"}</b>`:""}</span>
  <button class="${ok==="y"?"on":""}" onclick="setOk(${k},'y')">맞음</button><button class="${ok==="n"?"on":""}" onclick="setOk(${k},'n')">틀림</button>
  <span></span><span class="muted" style="grid-column:2/5">${ok==="n"?`맞는 홀드: <input list="dl${k}" id="fix${k}" value="${r[l+"_fix"]||""}" placeholder="H42 또는 -" onchange="setField('${l}_fix',this.value)"><datalist id="dl${k}">${opts}</datalist>`:""}</span></div>`}).join("");
 document.getElementById("note").value=r.note||"";}
function post(no,data){fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({no,data})});}
function setField(col,val){val=val.trim(); if(col.endsWith("_fix")&&val&&val!=="-"){val=val.toUpperCase().replace(/^[^GH\d]+/,""); if(/^\d+$/.test(val))val="H"+val;} rows[i][col]=val; post(rows[i].no,{[col]:val}); render();}
function setOk(k,v){const l=LIMBS[k]; rows[i][l+"_ok"]=v; if(v==="y")rows[i][l+"_fix"]=""; post(rows[i].no,{[l+"_ok"]:v,[l+"_fix"]:rows[i][l+"_fix"]}); render(); if(v==="n"){const e=document.getElementById("fix"+k); if(e){e.focus();e.select();}}}
function go(d){i=Math.min(rows.length-1,Math.max(0,i+d)); render();}
function nextUnreviewed(){const j=rows.findIndex((r,k)=>k>i&&!done(r)); if(j>=0){i=j;render();}}
async function applyCorpus(){document.getElementById("out").textContent="실행 중…"; const t=await (await fetch("/apply",{method:"POST"})).text(); document.getElementById("out").textContent=t;}
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT"){if(e.key==="Enter"){e.target.blur();go(0);} return;}
 if(e.key===" "){e.preventDefault();raw=!raw;render();} else if(e.key in KEY_Y){e.preventDefault();setOk(KEY_Y[e.key],"y");} else if(e.key in KEY_N){e.preventDefault();setOk(KEY_N[e.key],"n");} else if(e.key==="ArrowRight")go(1); else if(e.key==="ArrowLeft")go(-1); else if(e.key==="n")nextUnreviewed();});
init();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def _send(self, body, ctype="text/html; charset=utf-8", code=200):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/": return self._send(HTML.encode("utf-8"))
        if self.path == "/data":
            with LOCK: return self._send(json.dumps({"rows": load(), "routes": routes()}, ensure_ascii=False).encode("utf-8"), "application/json")
        if self.path.startswith("/img/"):
            p = os.path.join(REV, "img", os.path.basename(self.path.split("?")[0]))
            if os.path.exists(p):
                with open(p, "rb") as f: return self._send(f.read(), "image/jpeg")
        self._send(b"not found", code=404)
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(n)
        if self.path == "/save":
            d = json.loads(body)
            with LOCK:
                rows = load()
                for r in rows:
                    if r["no"] == d["no"]: r.update({k: v for k, v in d["data"].items() if k in FIELDS})
                save(rows)
            return self._send(b"ok", "text/plain")
        if self.path == "/apply":
            with LOCK:
                p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "stance_corpus.py"), A], capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=300)   # an inherited stdin pipe hung the child
            tail = "\n".join((p.stdout or "").strip().splitlines()[-6:]) + ("\n" + p.stderr[-800:] if p.returncode else "")
            return self._send(tail.encode("utf-8"), "text/plain; charset=utf-8")
        self._send(b"not found", code=404)


if __name__ == "__main__":
    if not os.path.exists(CSV): sys.exit(f"no {CSV} — run review_sheets.py first")
    url = f"http://localhost:{a.port}"; print("review UI:", url, "(Ctrl+C to stop)")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H); srv.daemon_threads = True; srv.serve_forever()
