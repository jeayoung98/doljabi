"""Flag review set (11/10). The sheet only labels a limb as "in the air" (A), never as a flag. Candidates by rule:
at the arrival frame B a foot is in the air and another limb moved in this row. Only rows with a video frame of B.
Step 1  flag_review.py cards   -> run/flag_review/cards/<n>.jpg, sheet_<k>.jpg (12 per sheet), cands.json
Step 2  (verdicts typed into run/flag_review/pre.json: {"<n>": "flag" | "no" | "unsure"})
Step 3  flag_review.py page    -> run/tf_misses/flag_review.html (served by the "tf-misses" preview);
        choices are kept in the browser's localStorage under "flag_review" and shown as JSON by the 내보내기 button.
Card: B frame, yellow ring = the foot in the air, green arrows = limbs that moved in this row (A -> B).
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1110_foot-off/flag_review.py cards|page
"""
import sys, csv, json, base64, pathlib, numpy as np, knn
from PIL import Image, ImageDraw, ImageFont

OUT = pathlib.Path("flag_review"); LIMB = ["왼손", "오른손", "왼발", "오른발"]


def frame(r, f):
    p = pathlib.Path("out/viz") / f"{r['video_id']}_{f}.jpg"
    return Image.open(p).convert("RGB") if p.exists() else None


def arrow(dr, a, b, col, w=5):
    dr.line([a, b], fill=col, width=w); v = np.subtract(b, a); n = np.linalg.norm(v) + 1e-6; u = v / n * 18; q = np.array([-u[1], u[0]]) * 0.6
    dr.polygon([tuple(b), tuple(np.subtract(b, u) + q), tuple(np.subtract(b, u) - q)], fill=col)


def cards():
    D = knn.load(); d = np.load("moves.npz"); ok = np.where(knn.ok_rows(d))[0]
    m = list(csv.DictReader(open("moves.csv", encoding="utf-8"))); B = d["B"][ok]
    mv, ca, cb, ea, eb = D["mv"], D["ca"], D["cb"], D["ea"], D["eb"]
    (OUT / "cards").mkdir(parents=True, exist_ok=True); font = ImageFont.truetype("malgun.ttf", 30); C = []
    for i in range(len(mv)):
        if not ((ca[i] < 3).all() and (cb[i] < 3).all()): continue
        ce = np.where(mv[i], cb[i], ca[i]); k = ok[i]; r = m[k]
        for l in (2, 3):
            if ce[l] != 2 or not (mv[i] & (np.arange(4) != l)).any(): continue
            im = frame(r, r["to_frame"])
            if im is None: continue
            sc = im.height / int(np.load(f"out/{r['video_id']}.npz")["hw"][0])
            arm, com = float(d["arm_px"][k]) * sc, d["com_a_px"][k] * sc; px = lambda p: tuple((np.asarray(p) * arm + com).tolist())
            foot = eb[i][l] if mv[i][l] else ea[i][l]; hip = B[i][[11, 12], :2].mean(0); dr = ImageDraw.Draw(im)
            for q in np.where(mv[i])[0]:
                if q != l: arrow(dr, px(ea[i][q]), px(eb[i][q]), (0, 255, 80))
            x, y = px(foot); dr.ellipse([x - 22, y - 22, x + 22, y + 22], outline=(255, 230, 0), width=6)
            cx, cy = px(B[i][[5, 6, 11, 12], :2].mean(0)); R = 2.6 * arm
            im = im.crop((int(max(0, cx - R)), int(max(0, cy - R * 1.15)), int(min(im.width, cx + R)), int(min(im.height, cy + R * 1.35))))
            im.thumbnail((420, 520)); n = len(C); im.save(OUT / "cards" / f"{n}.jpg", quality=82)
            hands = [q for q in (0, 1) if mv[i][q] and cb[i][q] < 2]
            C.append(dict(n=n, row=int(i), row_id=r["row_id"], foot=LIMB[l], went=bool(mv[i][l]), other_foot_on=bool(ce[5 - l] < 2),
                          hand_landed=bool(hands), leg=round(float(np.linalg.norm(foot - hip)), 2),
                          foot_dx=round(float(foot[0] - hip[0]), 2), foot_dy=round(float(foot[1] - hip[1]), 2),
                          hand_dx=round(float(eb[i][hands[0]][0] - hip[0]), 2) if hands else None, body=bool(D["body"][i]), test=bool(D["test"][i])))
    json.dump(C, open(OUT / "cands.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    for s in range(0, len(C), 12):                                        # contact sheets, 4 x 3, numbered
        sheet = Image.new("RGB", (4 * 330, 3 * 420), (20, 20, 20)); dr = ImageDraw.Draw(sheet)
        for j, c in enumerate(C[s:s + 12]):
            im = Image.open(OUT / "cards" / f"{c['n']}.jpg"); im.thumbnail((326, 416)); x, y = (j % 4) * 330, (j // 4) * 420
            sheet.paste(im, (x, y)); dr.text((x + 6, y + 2), str(c["n"]), fill=(255, 255, 0), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
        sheet.save(OUT / f"sheet_{s // 12}.jpg", quality=80)
    print(len(C), "cards,", (len(C) + 11) // 12, "sheets")


def page():
    C = json.load(open(OUT / "cands.json", encoding="utf-8")); pre = json.load(open(OUT / "pre.json", encoding="utf-8"))
    KO = {"flag": "플래깅", "no": "아님", "unsure": "애매함"}; cards = []
    for c in sorted(C, key=lambda c: (["unsure", "flag", "no"].index(pre[str(c["n"])][0]), c["n"])):
        v, why = pre[str(c["n"])]; b64 = base64.b64encode((OUT / "cards" / f"{c['n']}.jpg").read_bytes()).decode()
        radios = "".join(f'<label><input type=radio name=c{c["n"]} value={k}{" checked" if k == v else ""}> {t}</label>' for k, t in KO.items())
        cards.append(f'<div class=card data-n={c["n"]} data-pre={v}><img src="data:image/jpeg;base64,{b64}"><div><b>#{c["n"]}</b> {c["row_id"]} · {c["foot"]}<br>'
                     f'미리 판정: <b>{KO[v]}</b> — {why}<br>{radios}</div></div>')
    html = ("<!doctype html><meta charset=utf-8><title>플래깅 확인</title><style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}"
            ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}.card{border:1px solid #444;padding:6px;font-size:13px}"
            ".card img{width:100%}label{margin-right:10px;white-space:nowrap}.changed{border-color:#fa0}button{font-size:15px;padding:6px 12px}textarea{width:100%;height:80px}</style>"
            f"<h2>플래깅 확인 {len(C)}개</h2><p>노란 동그라미 = 허공에 있는 발. 초록 화살표 = 이 동작에서 움직인 손발. 도착 장면 기준. "
            "미리 판정은 그림을 보고 붙인 것이고, 틀린 것만 고르면 됨. 고른 값은 이 브라우저에 저장됨. 애매함 → 플래깅 → 아님 순서로 나열.</p>"
            "<button onclick=\"out.value=JSON.stringify(get())\">내보내기</button> <span id=cnt></span><textarea id=out readonly></textarea>"
            f"<div class=grid>{''.join(cards)}</div>"
            "<script>const K='flag_review';function get(){const o={};document.querySelectorAll('.card').forEach(c=>{o[c.dataset.n]=c.querySelector('input:checked').value});return o}"
            "function show(){let n=0;document.querySelectorAll('.card').forEach(c=>{const ch=c.querySelector('input:checked').value!=c.dataset.pre;c.classList.toggle('changed',ch);n+=ch});cnt.textContent='고친 것 '+n+'개'}"
            "try{const s=JSON.parse(localStorage.getItem(K)||'{}');for(const n in s){const e=document.querySelector(`input[name=c${n}][value=${s[n]}]`);if(e)e.checked=true}}catch(e){}"
            "document.addEventListener('change',()=>{try{localStorage.setItem(K,JSON.stringify(get()))}catch(e){};show()});show()</script>")
    pathlib.Path("tf_misses/flag_review.html").write_text(html, encoding="utf-8"); print(len(C), "cards", round(len(html) / 1e6, 1), "MB")


if __name__ == "__main__":
    {"cards": cards, "page": page}[sys.argv[1]]()
