"""Turn each clicked route-hold point into the hold's whole region on the clean wall image.

Flood fill in Lab colour from the click (holds are one colour, the wall is another), kept inside a window around the
click. A fill that is tiny, huge, or the colour of the surrounding wall (the click landed on the wall) falls back to a small disc. Clicks whose regions overlap are the
same hold and are merged (e.g. a hint click and a hand-added click on one big hold).

Usage: python -I holdclick_regions.py <holdclick dir>   (reads videos.json, holds_route.json, <video>.jpg)
Writes holds_route_regions.json {video: [polygon in normalized coords, ...]} and regions_<video>.jpg overlays.
"""
import sys, json, pathlib, numpy as np, cv2

DIR = pathlib.Path(sys.argv[1])
WIN, TOL, MIN_A, MAX_A, DISC, WALL_DE = 50, (7, 6, 6), 30, 4500, 12, 14   # px on the 540x960 image
V = json.loads((DIR / "videos.json").read_text(encoding="utf-8"))
S = json.loads((DIR / "holds_route.json").read_text(encoding="utf-8"))
out = {}
for v in V:
    img = cv2.imdecode(np.fromfile(str(DIR / V[v]["img"]), np.uint8), 1)
    h, w = img.shape[:2]; lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)
    masks = []
    for x, y, *_ in S[v]["holds"]:
        px, py = int(x * w), int(y * h)
        win = np.zeros((h + 2, w + 2), np.uint8); win[:] = 1                       # 1 = blocked for floodFill
        win[max(0, py - WIN) + 1:py + WIN + 1, max(0, px - WIN) + 1:px + WIN + 1] = 0
        m = win.copy()
        cv2.floodFill(lab.copy(), m, (px, py), 0, TOL, TOL, cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
        m = (m[1:-1, 1:-1] == 255).astype(np.uint8)
        ring = np.zeros((h, w), np.uint8); cv2.circle(ring, (px, py), WIN + 15, 1, 12)   # local wall colour
        wall = np.median(lab[ring > 0], 0); fill = lab[m > 0].mean(0) if m.any() else wall
        if not (MIN_A <= m.sum() <= MAX_A) or np.linalg.norm(fill - wall) < WALL_DE:      # tiny, huge, or wall-coloured
            m = np.zeros((h, w), np.uint8); cv2.circle(m, (px, py), DISC, 1, -1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for k, o in enumerate(masks):                                              # same hold -> merge
            if (o & m).sum() > 0.3 * min(o.sum(), m.sum()):
                masks[k] = o | m; break
        else:
            masks.append(m)
    polys, over = [], img.copy()
    for m in masks:
        c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        polys.append([[round(float(p[0][0]) / w, 4), round(float(p[0][1]) / h, 4)] for p in c])
        cv2.drawContours(over, [c], -1, (255, 0, 255), 2)
    for x, y, *_ in S[v]["holds"]:
        cv2.circle(over, (int(x * w), int(y * h)), 3, (0, 255, 255), -1)
    cv2.imwrite(str(DIR / f"regions_{v}.jpg"), over)
    out[v] = polys
    print(v, len(S[v]["holds"]), "clicks ->", len(polys), "holds")
(DIR / "holds_route_regions.json").write_text(json.dumps(out), encoding="utf-8")
