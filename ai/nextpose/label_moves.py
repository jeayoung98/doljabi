"""Precision sheet for the candidate list we hand over (11/03): one-limb moves from the real stances before the corpus moves,
across every problem with full moves, judged with the LOPO pose prior (fitted without that problem).
Sample: N_OK candidates drawn uniformly from the pool of every candidate graded safe/marginal (so the 가능 rate among them estimates
the precision of the whole handed-over list), N_BAD from the rest (end or during statics < 1, for specificity), plus each real move
as a blind control. Moves whose corpus data is wrong (stance/lopo/triage.csv, categories A/B/C) are skipped.
Each tile: start stance (grey) | candidate after the move (cyan, moved hold red), engine pelvis, wall photo.
usage: label_moves.py <analysis_dir> [--ok 40] [--bad 16] [--seed 0]
       label_moves.py <analysis_dir> --eval      (reads stance/label_moves/labels_filled*.csv, one file per labeller)
writes stance/label_moves/{tiles/*.jpg, labels.csv, index.html}
"""
import sys, os, csv, json, argparse, random, uuid, glob
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
import pose_prior as PP
from show_moves import cm_to_px, skeleton_cm, draw_model_skel, WHITE, CYAN
from label_sheet import imread, imwrite, GREY, PANEL_H

DATA_ERR = ("A_label", "B_pelvis_time", "C_mediapipe")


def ok(g): return g in ("safe", "marginal")


def evaluate(out):
    lab = {r["no"]: r for r in csv.DictReader(open(os.path.join(out, "labels.csv"), encoding="utf-8-sig"))}
    files = sorted(glob.glob(os.path.join(out, "labels_filled*.csv")))
    if not files: print("no labels_filled*.csv in", out); return
    ans = {os.path.basename(f): {r["no"]: r["answer"][0] for r in csv.DictReader(open(f, encoding="utf-8-sig"))} for f in files}
    L = []
    for name, A in ans.items():
        ctrl = [A[n] for n in A if lab[n]["control"] == "1"]
        rows = [(lab[n], A[n]) for n in A if lab[n]["control"] != "1" and A[n] in ("y", "n")]
        P = [v for r, v in rows if ok(r["model_grade"])]; N = [v for r, v in rows if not ok(r["model_grade"])]
        tp, fp = P.count("y"), P.count("n"); tn, fn = N.count("n"), N.count("y")
        f = lambda x, y: f"{x / y:.2f} ({x}/{y})" if y else "n/a"
        L += [f"[{name}] answered {len(A)} | controls (real moves) judged 가능 {f(ctrl.count('y'), len(ctrl))}",
              f"[{name}] precision of the handed-over list (가능 among model-ok) {f(tp, tp + fp)} | specificity (model rejects among human 불가) {f(tn, tn + fp)}"
              f" | model recall vs human 가능 {f(tp, tp + fn)}"]
    names = list(ans)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = [n for n in ans[names[i]] if n in ans[names[j]] and ans[names[i]][n] in "yn" and ans[names[j]][n] in "yn"]
            if not common: continue
            a = np.array([ans[names[i]][n] == "y" for n in common]); b = np.array([ans[names[j]][n] == "y" for n in common])
            po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
            L.append(f"agreement {names[i]} vs {names[j]}: {po:.2f} on {len(common)} | Cohen kappa {(po - pe) / (1 - pe) if pe < 1 else 1:.2f}")
    open(os.path.join(out, "label_eval.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--ok", type=int, default=40); ap.add_argument("--bad", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval", action="store_true"); a = ap.parse_args(); A = a.analysis_dir
    out = os.path.join(A, "stance", "label_moves")
    if a.eval: return evaluate(out)
    os.makedirs(os.path.join(out, "tiles"), exist_ok=True); S.GRID["static_samples"] = 10
    body, holds = PP.load_all(A)
    stances = [r for r in csv.DictReader(open(os.path.join(A, "stance", "corpus_stances.csv"), encoding="utf-8-sig")) if r["known"] == "4"]
    moves = [m for m in csv.DictReader(open(os.path.join(A, "stance", "corpus_moves.csv"), encoding="utf-8-sig")) if m["full"] == "1"]
    bad_moves = {int(r["no"]) for r in csv.DictReader(open(os.path.join(A, "stance", "lopo", "triage.csv"), encoding="utf-8")) if r["kind"] == "move" and r["category"] in DATA_ERR}
    lopo = {}
    pool, ctrls, ctx = [], [], {}
    for k, m in enumerate(moves, 1):
        if k in bad_moves: continue
        g = m["problem"]; H = holds(g); b = body[m["person"]]; co = S.coeff_table(os.path.join(A, "holds", g + "_coeffs.json"), H)
        if g not in lopo: lopo[g] = PP.fit_prior([r for r in stances if r["problem"] != g], body, holds, g)[0]
        S.PRIOR = lopo[g]
        frm = {l: m[l + "_from"] for l in S.LIMBS}
        J = S.joints(b, S.make_grid([(H[h]["x"], H[h]["y"]) for h in frm.values()], b))
        j0 = S.judge(frm, H, b, co, J)
        if not j0["pelvis"]: print("start stance has no pelvis, skip move", k); continue
        reach = S.reach_sets(frm, H, b, J, any_hold=False)
        # eval_success builds the grid around the REAL next stance's holds, which favours the real move; here the grid covers the
        # start holds plus every reachable hold, so each candidate gets pelvis samples on equal terms
        Jall = S.joints(b, S.make_grid([(H[h]["x"], H[h]["y"]) for h in frm.values()] + [(H[h]["x"], H[h]["y"]) for hs in reach.values() for h in hs], b))
        reach = S.reach_sets(frm, H, b, Jall, any_hold=False)
        for r in S.search_moves(frm, H, b, co, Jall, reach):
            if not r["pelvis"]: continue
            real = r["limb"] == m["limb"] and r["hold"] == m["hold_to"]
            (ctrls if real else pool).append(dict(move=k, problem=g, video=m["video"], limb=r["limb"], hold=r["hold"], grade=r["grade"], end=r["margin_end"], during=r["margin_during"], pelvis=r["pelvis"], control=int(real)))
        ctx[k] = (g, m["person"], frm, j0["pelvis"], co)
        print(f"move {k}: {len(pool)} pooled so far", flush=True)
    rng = random.Random(a.seed)
    okp = [c for c in pool if ok(c["grade"])]; badp = [c for c in pool if not ok(c["grade"])]
    pick = rng.sample(okp, min(a.ok, len(okp))) + rng.sample(badp, min(a.bad, len(badp))) + ctrls
    rng.shuffle(pick)
    print(f"pool: ok {len(okp)} not-ok {len(badp)} | picked ok {min(a.ok, len(okp))} bad {min(a.bad, len(badp))} controls {len(ctrls)}")

    walls = {}
    def base_of(g):
        if g not in walls:
            hm = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")); H = holds(g)
            wall = imread(os.path.join(A, "inventory", "groups", g + "_wall.jpg")); px = np.vstack([h["poly_px"] for h in H.values() if h["route"]])
            x0, y0 = max(0, int(px[:, 0].min() - 120)), max(0, int(px[:, 1].min() - 160)); x1, y1 = min(wall.shape[1], int(px[:, 0].max() + 120)), min(wall.shape[0], int(px[:, 1].max() + 80))
            k = PANEL_H / (y1 - y0); base = cv2.resize(wall[y0:y1, x0:x1], None, fx=k, fy=k)
            poly = {h: ((d["poly_px"] - [x0, y0]) * k).astype(np.int32) for h, d in H.items()}
            for h, d in H.items():
                if d["route"]: cv2.polylines(base, [poly[h]], True, (200, 200, 200), 1)
            walls[g] = (base, poly, lambda q, hm=hm, x0=x0, y0=y0, k=k: (np.asarray(cm_to_px(q[0], q[1], hm), float) - [x0, y0]) * k)
        return walls[g]

    def panel(g, b, st, pe, co, title, moved=None, color=CYAN):
        base, poly, to_img = base_of(g); im = base.copy()
        if moved: cv2.polylines(im, [poly[st[moved]]], True, (0, 0, 255), 4)
        draw_model_skel(im, skeleton_cm(b, np.array(pe[:2]), pe[2], st, holds(g), co), to_img, color, 3)
        head = np.full((40, im.shape[1], 3), 25, np.uint8); cv2.putText(head, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        return np.vstack([head, im])

    rows = []
    for n, c in enumerate(pick, 1):
        g, p, frm, p0, co = ctx[c["move"]]; b = body[p]; st = {**frm, c["limb"]: c["hold"]}
        im = np.hstack([panel(g, b, frm, p0, co, "start", color=GREY), np.full((PANEL_H + 40, 6, 3), 60, np.uint8),
                        panel(g, b, st, c["pelvis"], co, f"after: {c['limb']} -> {c['hold'].split('-')[-1]}", c["limb"])])
        strip = np.full((44, im.shape[1], 3), 25, np.uint8); cv2.putText(strip, f"#{n:02d}  {g}  {c['limb']} -> {c['hold'].split('-')[-1]}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        name = f"{n:02d}.jpg"; imwrite(os.path.join(out, "tiles", name), np.vstack([strip, im]))
        rows.append(dict(no=f"{n:02d}", problem=g, video=c["video"], move_no=c["move"], limb=c["limb"], hold=c["hold"], model_grade=c["grade"], model_end=c["end"], model_during=c["during"], control=c["control"], tile=name))
    with open(os.path.join(out, "labels.csv"), "w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    html = ["<html><head><meta charset='utf-8'><title>가능/불가 라벨 (1수 후보)</title><style>body{background:#111;color:#ddd;font-family:sans-serif;margin:0 12px} .t{margin:10px 0;background:#1b1b1b;padding:6px} img{display:block;max-width:100%} "
            "button{margin:3px;padding:6px 14px;font-size:15px} .on{background:#4c4;color:#000} .onx{background:#c44;color:#fff} .onq{background:#cc4;color:#000} #bar{position:sticky;top:0;background:#222;padding:8px;z-index:9} .row{display:flex;align-items:center;gap:12px;font-size:16px;flex-wrap:wrap}</style></head><body>",
            "<div id='bar'>왼쪽 = 시작 자세(회색), 오른쪽 = 손발 하나를 옮긴 뒤(청록). 빨간 테두리 = 옮긴 손발의 홀드. 팔꿈치·무릎(가는 선)은 모델 추정. "
            "<b>오른쪽 자세를 실제로 취해서 버틸 수 있나</b>를 고른다 (모델 판정은 숨김). 불가면 이유도: 관절(자세가 안 나옴) / 힘(자세는 되지만 못 버팀). "
            "<b>답은 이 브라우저에만 저장된다. 끝나면 CSV 내보내기 → 파일 이름 끝에 본인 이름을 붙여 stance/label_moves/ 에 저장</b> (예 labels_filled_jy.csv). "
            "<span id='cnt'></span> <button onclick='exp()'>CSV 내보내기</button> <button onclick='clearAll()'>답 모두 지우기</button></div>"]
    for r in rows:
        html.append(f"<div class='t' id='t{r['no']}'><img loading=lazy src='tiles/{r['tile']}'><div class='row'><span>#{r['no']} {r['problem']} {r['limb']} → {r['hold'].split('-')[-1]}</span>"
                    + "".join(f"<button onclick=\"ans('{r['no']}','{v}')\" id='b{r['no']}{v}'>{t}</button>" for v, t in (("y", "가능"), ("nj", "불가 — 관절"), ("nf", "불가 — 힘"), ("q", "모름"))) + "</div></div>")
    html.append(f"<script>const SHEET='moves_{uuid.uuid4().hex[:8]}';")
    html.append("""
const K='label_'+SHEET; let A={}; try{A=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){} const V=['y','nj','nf','q'], C={y:'on',nj:'onx',nf:'onx',q:'onq'};
function save(){try{localStorage.setItem(K,JSON.stringify(A))}catch(e){}}
function clearAll(){if(confirm('이 시트의 답을 모두 지울까요?')){A={};save();paint();}}
function paint(){for(const t of document.querySelectorAll('.t')){const no=t.id.slice(1);for(const v of V){const b=document.getElementById('b'+no+v);b.className=(A[no]===v)?C[v]:'';}}
 document.getElementById('cnt').textContent=Object.keys(A).length+' / '+document.querySelectorAll('.t').length+' 답함';}
function ans(no,v){A[no]=v;save();paint();}
function exp(){let s='no,answer\\n';for(const no of Object.keys(A).sort())s+=no+','+A[no]+'\\n';const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+s],{type:'text/csv'}));a.download='labels_filled_'+(prompt('이름(영문 이니셜)')||'x')+'.csv';a.click();}
paint();</script></body></html>""")
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write("\n".join(html)); print(f"{len(rows)} tiles -> {out}")


if __name__ == "__main__": main()
