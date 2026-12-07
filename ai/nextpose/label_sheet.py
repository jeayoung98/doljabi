"""Specificity check: can a person tell which of the model's candidates are physically possible? Samples N candidates from the
2-step tree (stratified over the model's grade so impossible ones are included), draws each as a row of panels — start | after step 1
| after step 2 — WITHOUT the model's verdict, and writes a one-page HTML where you click 가능 / 불가(관절) / 불가(힘) / 모름 per
candidate and export a CSV. label_eval.py scores the model against those answers (any answer starting with n = 불가).
v2 (10/28): panels side by side instead of overlaid skeletons, 1.5× bigger, the moved limb's hold outlined, pelvis = the engine's
natural pelvis (pose prior) for every panel including the start.
usage: label_sheet.py <analysis_dir> <problem> --person P4 --stance LH=..,RH=..,LF=..,RF=.. [--n 40] [--seed 0]
reads  stance/<G>/plan/tree.csv      writes stance/<G>/plan/label/{tiles/*.jpg, labels.csv, index.html}
"""
import sys, os, csv, json, argparse, ast, random, uuid
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
from show_moves import cm_to_px, skeleton_cm, draw_model_skel, WHITE, CYAN, MAG

imread = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
imwrite = lambda p, im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(p)
GREY = (150, 150, 150); PANEL_H = 900


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("problem"); ap.add_argument("--person", required=True); ap.add_argument("--stance", required=True)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--controls", default="", help="real move chains mixed in blind, e.g. 'LH=G16-H07;LH=G16-H07,RH=G16-H08' (one tile per chain, drawn like the others)")
    a = ap.parse_args(); A, g = a.analysis_dir, a.problem
    plan = os.path.join(A, "stance", g, "plan"); out = os.path.join(plan, "label"); os.makedirs(os.path.join(out, "tiles"), exist_ok=True); S.GRID["static_samples"] = 10
    hm = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")); H = S.load_holds(hm); co = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), H)
    cl = next(r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig")) if list(r.values())[0] == a.person)
    body = S.body_row(cl); start = {l: None for l in S.LIMBS}; start.update(dict(kv.split("=") for kv in a.stance.split(",")))
    tree = {r["id"]: r for r in csv.DictReader(open(os.path.join(plan, "tree.csv"), encoding="utf-8-sig"))}
    for r in tree.values(): r["end"] = float(r["margin_end"] or 0); r["dur"] = float(r["margin_during"] or 0); r["pel"] = ast.literal_eval(r["pelvis"]) if r["pelvis"] else None
    stance_of = lambda rid: ({**start, tree[rid]["limb"]: tree[rid]["hold"]} if tree[rid]["depth"] == "1" else {**stance_of(tree[rid]["parent"]), tree[rid]["limb"]: tree[rid]["hold"]})

    def pelvis(rid):
        """engine pelvis: tree.csv's (the natural pelvis that holds) or, for the start / a stance with no static pass, judge()'s"""
        st = start if rid is None else stance_of(rid); r = None if rid is None else tree[rid]
        if r and r["pel"]: return (r["pel"][0], r["pel"][1]), r["pel"][2]
        j = S.judge(st, H, body, co, S.joints(body, S.make_grid([(H[h]["x"], H[h]["y"]) for h in st.values() if h], body)))
        return ((j["pelvis"][0], j["pelvis"][1]), j["pelvis"][2]) if j["pelvis"] else None

    # ---- stratified sample: drawable candidates (kinematically reachable), by model grade
    cands = [r for r in tree.values() if r["grade"] != "unreachable" and r["undo"] != "True"]
    rng = random.Random(a.seed); groups = {}
    for r in cands: groups.setdefault(("ok" if r["grade"] in ("safe", "marginal") else "end_ok" if r["end"] >= 1 else "bad"), []).append(r)
    per = max(1, a.n // max(1, len(groups))); pick = []
    for k, lst in groups.items(): rng.shuffle(lst); pick += lst[:per]
    rest = [r for r in cands if r not in pick]; rng.shuffle(rest); pick += rest[: max(0, a.n - len(pick))]
    # ---- controls: real move chains, judged and drawn exactly like candidates, shuffled in (labels.csv marks them control=1)
    for ci, chain in enumerate([c for c in a.controls.split(";") if c.strip()], 1):
        st = dict(start); steps = []
        for kv in chain.split(","):
            l, h = kv.split("="); st = {**st, l: h}; steps.append((l, h, dict(st)))
        j = S.judge(st, H, body, co, S.joints(body, S.make_grid([(H[h]["x"], H[h]["y"]) for h in st.values() if h], body)))
        pick.append(dict(id=f"ctrl_{ci:02d}", depth=str(len(steps)), parent="", limb=steps[-1][0], hold=steps[-1][1], stance=" ".join(f"{l}={st[l]}" for l in S.LIMBS), grade="ctrl",
                         end=float(j["margin"] or 0), dur=0.0, pel=j["pelvis"], undo="False", steps=steps, control=1))
    rng.shuffle(pick)
    print("sample:", {k: sum(1 for r in pick if r in v) for k, v in groups.items()}, "of", {k: len(v) for k, v in groups.items()}, "| controls", sum(1 for r in pick if r.get("control")))
    # ---- panels
    wall = imread(os.path.join(A, "inventory", "groups", g + "_wall.jpg")); px = np.vstack([h["poly_px"] for h in H.values() if h["route"]])
    x0, y0, x1, y1 = max(0, int(px[:, 0].min() - 120)), max(0, int(px[:, 1].min() - 160)), min(wall.shape[1], int(px[:, 0].max() + 120)), min(wall.shape[0], int(px[:, 1].max() + 80))
    k = PANEL_H / (y1 - y0); to_img = lambda q: (np.asarray(cm_to_px(q[0], q[1], hm), float) - [x0, y0]) * k; base = cv2.resize(wall[y0:y1, x0:x1], None, fx=k, fy=k)
    poly = {h: ((d["poly_px"] - [x0, y0]) * k).astype(np.int32) for h, d in H.items() if d["route"]}
    for h, pp in poly.items(): cv2.polylines(base, [pp], True, (200, 200, 200), 1); cv2.putText(base, h.split("-")[-1], tuple(pp.min(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

    def panel(st, pe, title, moved=None, color=CYAN):
        im = base.copy()
        if moved: cv2.polylines(im, [poly[st[moved]]], True, (0, 0, 255), 4)   # the hold the limb moved to, red
        draw_model_skel(im, skeleton_cm(body, pe[0], pe[1], st, H, co), to_img, color, 3)
        head = np.full((40, im.shape[1], 3), 25, np.uint8); cv2.putText(head, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        return np.vstack([head, im])

    p0 = pelvis(None); rows = []
    for n, r in enumerate(pick, 1):
        panels = [panel(start, p0, "start", color=GREY)]; desc = []
        if r.get("control"):   # real chain: every intermediate stance judged for its own pelvis
            chain = []
            for i, (l, h, st) in enumerate(r["steps"], 1):
                j = S.judge(st, H, body, co, S.joints(body, S.make_grid([(H[x]["x"], H[x]["y"]) for x in st.values() if x], body)))
                if not j["pelvis"]: break
                chain.append((st, ((j["pelvis"][0], j["pelvis"][1]), j["pelvis"][2]), l, h))
            if len(chain) < len(r["steps"]): print("control unreachable:", r["id"]); continue
        else:
            pe = pelvis(r["id"])
            if pe is None: continue
            nodes = [tree[r["parent"]], r] if r["depth"] == "2" else [r]; chain = []
            for c in nodes:
                pc = pe if c is r else pelvis(c["id"])
                if pc is None: break
                chain.append((stance_of(c["id"]), pc, c["limb"], c["hold"]))
            if len(chain) < len(nodes): continue
        for i, (st, pc, l, h) in enumerate(chain, 1):
            desc.append(f"{i}수 {l}→{h.split('-')[-1]}"); panels.append(panel(st, pc, f"after step {i}: {l} -> {h.split('-')[-1]}", l, CYAN if i == 1 else MAG))
        gap = np.full((panels[0].shape[0], 6, 3), 60, np.uint8); im = np.hstack(sum([[p, gap] for p in panels], [])[:-1])
        strip = np.full((44, im.shape[1], 3), 25, np.uint8); cv2.putText(strip, f"#{n:02d}   " + "   ".join(desc), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        name = f"{n:02d}.jpg"; imwrite(os.path.join(out, "tiles", name), np.vstack([strip, im]))
        rows.append(dict(no=f"{n:02d}", id=r["id"], depth=r["depth"], move="  ".join(desc), stance=r["stance"], model_grade=r["grade"], model_end=r["end"], model_during=r["dur"], control=int(bool(r.get("control"))), tile=name, 가능=""))
    with open(os.path.join(out, "labels.csv"), "w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # ---- blind labelling page (answers in localStorage, export → labels_filled.csv)
    html = ["<html><head><meta charset='utf-8'><title>가능/불가 라벨</title><style>body{background:#111;color:#ddd;font-family:sans-serif;margin:0 12px} .t{margin:10px 0;background:#1b1b1b;padding:6px} img{display:block;max-width:100%} "
            "button{margin:3px;padding:6px 14px;font-size:15px} .on{background:#4c4;color:#000} .onx{background:#c44;color:#fff} .onq{background:#cc4;color:#000} #bar{position:sticky;top:0;background:#222;padding:8px;z-index:9} .row{display:flex;align-items:center;gap:12px;font-size:16px}</style></head><body>",
            f"<div id='bar'><b>{g}</b> 왼쪽 = 시작 자세(회색), 가운데 = 1수 후(청록), 오른쪽 = 2수 후(마젠타). 빨간 테두리 = 이번에 옮긴 손발의 홀드. 팔꿈치·무릎(가는 선)은 모델의 굽힘 추정. "
            f"<b>마지막 자세를 실제로 취해서 버틸 수 있나</b>를 고른다 (모델 판정은 숨김). 불가면 이유도: 관절(자세가 안 나옴) / 힘(자세는 되지만 못 버팀). "
            f"<span id='cnt'></span> <button onclick='exp()'>CSV 내보내기 (labels_filled.csv)</button> <button onclick='clearAll()'>답 모두 지우기</button></div>"]
    for r in rows:
        html.append(f"<div class='t' id='t{r['no']}'><img src='tiles/{r['tile']}'><div class='row'><span>#{r['no']} {r['move']}</span>"
                    + "".join(f"<button onclick=\"ans('{r['no']}','{v}')\" id='b{r['no']}{v}'>{t}</button>" for v, t in (("y", "가능"), ("nj", "불가 — 관절"), ("nf", "불가 — 힘"), ("q", "모름"))) + "</div></div>")
    # answers live in localStorage under a key unique to THIS sheet (10/29: the old key was the page path, so a regenerated sheet at the
    # same path silently showed the previous sheet's answers — the v5 export was v4's answers plus four clicks)
    html.append(f"<script>const SHEET='{g}_{uuid.uuid4().hex[:8]}';")
    html.append("""
const K='label_'+SHEET; let A=JSON.parse(localStorage.getItem(K)||'{}'); const V=['y','nj','nf','q'], C={y:'on',nj:'onx',nf:'onx',q:'onq'};
function clearAll(){if(confirm('이 시트의 답을 모두 지울까요?')){A={};localStorage.setItem(K,'{}');paint();}}
function paint(){for(const t of document.querySelectorAll('.t')){const no=t.id.slice(1);for(const v of V){const b=document.getElementById('b'+no+v);b.className=(A[no]===v)?C[v]:'';}}
 document.getElementById('cnt').textContent=Object.keys(A).length+' / '+document.querySelectorAll('.t').length+' 답함';}
function ans(no,v){A[no]=v;localStorage.setItem(K,JSON.stringify(A));paint();}
function exp(){let s='no,answer\\n';for(const no of Object.keys(A).sort())s+=no+','+A[no]+'\\n';const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+s],{type:'text/csv'}));a.download='labels_filled.csv';a.click();}
paint();</script></body></html>""")
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write("\n".join(html)); print(f"{len(rows)} tiles → {out}\\index.html  (답을 다 하면 CSV 내보내기 → {out}\\labels_filled.csv 로 저장 → label_eval.py)")


if __name__ == "__main__": main()
