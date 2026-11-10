"""Side-by-side viewer of the transformer's misses on test v2 single limb -> hold rows (11/09).
Left: what the person did (arrival frame, start dot -> arrival ring of the moving limb). Right: what the transformer
predicted from the start frame (its top 3, any limb, numbered arrows). Uses run/tf_misses/cands.pkl (tf_misses.py).
Writes run/tf_misses/pairs.html (images embedded, open in any browser).
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1110_candidate-review/tf_pairs.py
"""
import sys, csv, io, base64, pickle, pathlib, numpy as np, knn
from PIL import Image, ImageDraw, ImageFont
sys.argv = sys.argv[:1]
import tf_curve as T

OUT = pathlib.Path("tf_misses"); LIMB = ["왼손", "오른손", "왼발", "오른발"]
COL = [(255, 60, 60), (255, 160, 0), (200, 80, 255)]
font = ImageFont.truetype("malgun.ttf", 24)
D = knn.load(); d = np.load("moves.npz"); ok = np.where(knn.ok_rows(d))[0]
CSV = list(csv.DictReader(open("moves.csv", encoding="utf-8")))


def frame(r, f):
    p = pathlib.Path("out/viz") / f"{r['video_id']}_{f}.jpg"
    if not p.exists(): p = next(pathlib.Path("..").glob(f"holdclick*/{r['video_id']}.jpg"), None)
    H = int(np.load(f"out/{r['video_id']}.npz")["hw"][0])
    im = Image.open(p).convert("RGB") if p else Image.new("RGB", (int(H * 9 / 16), H), (40, 40, 40))
    return im, im.height / H, bool(p and p.name.startswith(r["video_id"] + "_"))


def arrow(dr, a, b, col, w=5):
    dr.line([a, b], fill=col, width=w); v = np.subtract(b, a); n = np.linalg.norm(v) + 1e-6; u = v / n * 18; q = np.array([-u[1], u[0]]) * 0.6
    dr.polygon([tuple(b), tuple(np.subtract(b, u) + q), tuple(np.subtract(b, u) - q)], fill=col)


if __name__ == "__main__":                       # frame / arrow are imported by eff_pairs.py
    C = pickle.load(open(OUT / "cands.pkl", "rb"))
    te = np.where(D["test"])[0]
    miss = sorted([i for i in te if T.kind(D, i) == "single -> hold" and T.rank(D, i, C[i]) >= 10], key=lambda i: (D["vid"][i], i))
    cards = []
    for n, i in enumerate(miss):
        k = ok[i]; r = CSV[k]; l = int(np.where(D["mv"][i])[0][0])
        panels = []
        for side in ("실제", "예측"):
            im, sc, real = frame(r, r["to_frame"] if side == "실제" else r["from_frame"])
            arm, com = float(d["arm_px"][k]) * sc, d["com_a_px"][k] * sc; px = lambda p: tuple((np.asarray(p) * arm + com).tolist())
            dr = ImageDraw.Draw(im)
            for h in D["holds"][i]: x, y = px(h); dr.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 255, 255), width=2)
            if side == "실제":
                a, b = px(D["ea"][i][l]), px(D["eb"][i][l]); arrow(dr, a, b, (0, 255, 80))
                dr.ellipse([b[0] - 20, b[1] - 20, b[0] + 20, b[1] + 20], outline=(0, 255, 80), width=6)
                title = f"실제: {LIMB[l]} 이동" + ("" if real else " (영상 프레임 없음, 빈 벽 사진)")
            else:
                for j, c in enumerate(C[i][:3]):
                    for m in np.where(c[0])[0]:
                        a, b = px(D["ea"][i][m]), px(c[1][m]); arrow(dr, a, b, COL[j])
                        dr.text((b[0] + 12, b[1] - 12), str(j + 1), fill=COL[j], font=font, stroke_width=3, stroke_fill=(0, 0, 0))
                title = "예측 1~3위: " + ", ".join(f"{j + 1} {'+'.join(LIMB[m] for m in np.where(c[0])[0])}" for j, c in enumerate(C[i][:3]))
            cx, cy = px(D["ea"][i].mean(0)); R = 3.0 * arm
            im = im.crop((int(max(0, cx - R)), int(max(0, cy - R * 1.25)), int(min(im.width, cx + R)), int(min(im.height, cy + R * 1.25))))
            im.thumbnail((420, 560)); panels.append((title, im))
        imgs = []
        for title, im in panels:
            b = io.BytesIO(); im.save(b, "JPEG", quality=80); imgs.append((title, base64.b64encode(b.getvalue()).decode()))
        dist = np.linalg.norm(D["eb"][i][l] - D["ea"][i][l])
        cards.append(f'<div class=card><h3>#{n} {r["row_id"]} · {LIMB[l]} · 이동 {dist:.2f} arm</h3><div class=row>'
                     + "".join(f'<figure><figcaption>{t}</figcaption><img src="data:image/jpeg;base64,{s}"></figure>' for t, s in imgs) + "</div></div>")
    html = ("<!doctype html><meta charset=utf-8><title>예측 vs 실제</title><style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}"
            ".row{display:flex;gap:8px}figure{margin:0;flex:1;min-width:0}figcaption{font-size:14px;margin:4px 0}img{max-width:420px;width:100%}"
            ".card{border-bottom:1px solid #444;padding:12px 0}h3{margin:4px 0;font-size:16px}</style>"
            f"<h2>transformer가 10위 안에 못 넣은 손발 하나 → 홀드 {len(miss)}개 (test v2)</h2>"
            "<p>왼쪽 = 사람이 실제로 한 동작(도착 프레임, 초록 화살표). 오른쪽 = 출발 프레임에서 transformer가 낸 1~3위(빨강 1, 주황 2, 보라 3). 흰 점 = 홀드 점.</p>"
            + "".join(cards))
    (OUT / "pairs.html").write_text(html, encoding="utf-8"); print(len(miss), "cards", round(len(html) / 1e6, 1), "MB")
