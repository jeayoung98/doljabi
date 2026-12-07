"""하얀색문제 힘 방향 판단 검수 페이지(단일 HTML, 서버 없이 열림).
  python build_review.py <프로젝트 루트> <force8_white.json> <출력 html>"""
import base64, json, math, sys
import cv2, numpy as np

root, fjson, out = sys.argv[1:4]
c = json.load(open(root + "/1026암장/8]/하얀색문제.json", encoding="utf-8"))
F = json.load(open(fjson, encoding="utf-8"))
img = cv2.imdecode(np.fromfile(root + "/1026암장/8]/20261026_211555.jpg", np.uint8), cv2.IMREAD_COLOR)
FR = {h["id"]: h for h in F["holds"]}

# 면별 판단 근거 (force8.py 의 J 와 같은 순서)
WHY = {
    1: [dict(obs="위쪽 둘레가 두껍고 둥근 테두리로 이어진다. 손가락이 걸릴 만한 각진 모서리나 안쪽으로 파인 입술은 보이지 않는다.",
             reason="sloper 라서 걸림 없이 손바닥 마찰로 쓰는 면으로 봤다. 위를 바라보는 면이라 아래(D)로 거는 힘을 받는다. 매달리기(pull)보다 위에서 누르기(push, 맨틀)가 세다.",
             alt="테두리 안쪽(오목면 쪽)에 손가락이 걸리는 턱이 있다면 pull 이 더 세질 수 있다."),
         dict(obs="오른쪽 둘레가 위에서 아래까지 길게 둥근 테두리로 이어진다.",
              reason="오른쪽을 바라보는 둥근 면 → 손바닥을 대고 왼쪽(L)으로 당기는 사이드풀·누르기에 쓰는 면으로 봤다.",
              alt="오른쪽 테두리가 벽에 거의 붙어 있어 손이 안 들어가면 이 면은 빼야 한다."),
         dict(obs="홀드 가운데가 왼쪽 아래로 열린 깊은 오목면(스쿱)이다. 그림자가 오목면 안쪽에 진다.",
              reason="오목면 안쪽 벽은 왼쪽 아래를 바라본다 → 손바닥으로 오른쪽 위(UR)로 누르면 받아 준다(가스통·언더 누르기). 외곽선 밖에서는 안 보이는 면이라 방향은 둘레로 계산하지 않고 내가 정한 값(ψ=45°)이다.",
              alt="오목면이 실제로는 아래쪽을 더 많이 본다면 위(U)로 누르는 언더 성격이 커진다.")],
    2: [dict(obs="가로로 긴 바나나 모양이고, 위쪽 가운데가 오목한 골처럼 파여 있다. 둘레가 전부 둥글다.",
             reason="sloper 의 쓰는 면은 위쪽 골 하나로 봤다. 위를 바라보니 아래(D)로 거는 힘을 받고, 걸림이 없어 pull 보다 push(맨틀·손바닥 누르기)가 세다.",
             alt="골 안쪽 벽(왼쪽 끝, 오른쪽 끝)을 옆으로 누르는 쓰임이 있다면 L·R 쪽 push 가 더 커져야 한다.")],
    3: [dict(obs="위 끝이 평평하게 잘려 있고 밝은 모서리 선이 보인다(위를 보는 평평한 면).",
             reason="crimp 의 엣지로 봤다. 위를 바라보는 엣지라 손가락 끝을 얹고 아래(D)로 당긴다. 손가락 한 마디만 걸린다고 봤다.",
             alt="위 끝이 둥글게 깎여 있다면 엣지가 아니라 몸통 면이다."),
         dict(obs="왼쪽 긴 변이 비스듬히 이어진다. 오른쪽은 4번 홀드와 바로 붙어 있다.",
              reason="3·4번이 한 쌍이라면 바깥쪽 변(3번 왼쪽, 4번 오른쪽)을 쓴다고 보고, 왼쪽을 바라보는 보조 엣지 → 오른쪽(R)으로 당기는 사이드풀로 넣었다.",
              alt="실제로는 3·4번 사이 틈에 손가락을 넣는 구조일 수 있다. 그러면 3번 오른쪽 변(→ L 당김)이 맞다.")],
    4: [dict(obs="세로로 긴 캡슐 모양이고 둘레가 전부 둥글다. 오른쪽 아래 둘레에 그림자가 진다.",
             reason="그림자가 지는 쪽이 벽에서 들려 있는(엣지가 있는) 쪽이라고 보고, 오른쪽을 바라보는 엣지 → 왼쪽(L)으로 당기는 사이드풀로 봤다.",
             alt="근거가 그림자 하나뿐이다. 3번 쪽(왼쪽) 변이 엣지라면 오른쪽(R)으로 당기는 게 맞다.")],
    5: [dict(obs="`\\` 방향으로 기운 막대 모양. 오른쪽 위 대각선 변이 둥글게 말린 입술처럼 보이고, 그 근처에 초크 자국이 있다. START 7 홀드.",
             reason="jug 이니 손이 말려 들어가는 깊은 입술이 있다. 초크가 묻은 오른쪽 위 변을 입술로 봤다. 오른쪽 위를 바라보니 아래~왼쪽 아래(D·DL)로 당길 때 가장 세다.",
             alt="입술이 왼쪽 아래 변이라면 방향이 반대(UR)가 된다. 다만 START 홀드는 보통 아래로 당기니 지금 판단 쪽이 자연스럽다.")],
    6: [dict(obs="납작한 사다리꼴 모양이고 위쪽 변이 오른쪽으로 올라간다.",
             reason="chip 이라 주로 발로 디딘다. 위 면을 아래(D)로 누르는 push 가 주 용도이고, 손끝으로 잠깐 거는 pull 0.4 를 넣었다. 위 면이 살짝 기울어 DR 쪽 값도 생긴다.",
             alt="")],
    7: [dict(obs="작고 둥근 원뿔 모양. 아래쪽에 그림자가 진다(튀어나와 있다).",
             reason="chip → 위 면을 아래(D)로 디디는 push 가 주 용도. 손끝 pull 0.4.", alt="")],
    8: [dict(obs="작고 둥근 원뿔 모양. 아래쪽 그림자가 진해서 꽤 튀어나와 있다.",
             reason="chip → 위 면을 아래(D)로 디디는 push 가 주 용도. 손끝 pull 0.4.", alt="")],
    9: [dict(obs="작고 둥근 원뿔 모양. 아래쪽에 그림자가 진다.",
             reason="chip → 위 면을 아래(D)로 디디는 push 가 주 용도. 손끝 pull 0.4.", alt="")],
    10: [dict(obs="아주 작은 세로 조각. 오른쪽이 11번과 바로 붙어 있어 둘이 한 쌍처럼 보인다.",
              reason="한 쌍의 바깥쪽 변을 쓴다고 보고, 왼쪽을 바라보는 엣지 → 오른쪽(R)으로 당기는 사이드풀로 봤다.",
              alt="둘 사이 틈이나 위 끝을 쓰는 거라면 방향이 달라진다(위 끝이면 D).")],
    11: [dict(obs="10번 오른쪽 위에 붙은 작은 조각. 오른쪽 둘레에 진한 그림자가 진다.",
              reason="그림자 진 오른쪽 변을 엣지로 봤다 → 왼쪽(L)으로 당기는 사이드풀.",
              alt="10번과 같은 가정이다. 위 끝을 쓰는 거라면 D 가 맞다.")],
    12: [dict(obs="가로로 긴 판이고 오른쪽 끝이 뾰족하다. 위쪽 변이 곧게 이어진다.",
              reason="crimp 의 엣지는 위쪽 변 → 아래(D)로 당긴다. 위쪽 변이 약간 기울어 DL 쪽 값도 조금 있다.",
              alt="")],
    13: [dict(obs="가로 판이고 위쪽 변이 오른쪽으로 올라간다.",
              reason="crimp 의 엣지는 위쪽 변 → 아래(D)로 당긴다. 변이 오른쪽으로 올라가서 힘 방향이 오른쪽 아래(DR) 쪽으로 조금 기운다.",
              alt="")],
    14: [dict(obs="세로로 긴 큰 판. 위 끝이 둥글다.",
              reason="sloper → 위 끝 둥근 면을 아래(D)로 누르거나 매달린다. push 가 pull 보다 세다.",
              alt=""),
         dict(obs="오른쪽 위에 오목하게 파인 홈이 있다(외곽선이 안쪽으로 들어감).",
              reason="홈 안쪽 면은 오른쪽(약간 위)을 바라본다 → 손바닥으로 왼쪽(L~DL)으로 누르거나 당기는 면으로 봤다. 방향은 내가 정한 값(ψ=250°).",
              alt="홈이 손가락이 걸릴 만큼 깊다면 pull 이 더 커져야 한다.")],
}
ANCHOR = {(1, 2): (1240, 1260), (14, 1): (2200, 770)}   # 둘레로 계산하지 않은 면의 표시 위치(원본 좌표)
FACE_KO = {"jug_lip": "jug 입술", "crimp_lip": "crimp 엣지", "crimp_lip2": "crimp 보조 엣지", "sloper_face": "sloper 면", "chip_top": "chip 위 면"}
CONF = {1: "중간", 2: "높음", 3: "중간", 4: "낮음", 5: "중간", 6: "높음", 7: "높음", 8: "높음", 9: "높음", 10: "낮음", 11: "낮음", 12: "높음", 13: "높음", 14: "중간"}
RANGES = {1: [(150, 210), (240, 300), None], 2: [(130, 230)], 3: [(150, 215), (60, 120)], 4: [(240, 300)], 5: [(170, 235)],
          6: [(135, 225)], 7: [(135, 225)], 8: [(135, 225)], 9: [(135, 225)], 10: [(60, 120)], 11: [(240, 300)],
          12: [(145, 215)], 13: [(145, 215)], 14: [(150, 210), None]}
wrap = lambda d: (d + 180) % 360 - 180

def edge_list(P):
    cen = P.mean(0); out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; d = b - a; Ln = np.linalg.norm(d)
        if Ln < 1e-6: continue
        n = np.array([d[1], -d[0]]) / Ln
        if np.dot((a + b) / 2 - cen, n) < 0: n = -n
        out.append((i, math.degrees(math.atan2(-n[0], n[1])) % 360))
    return out

holds = []
for a in c["annotations"]:
    hid = a["id"]; P = np.array(a["segmentation"][0]).reshape(-1, 2); E = edge_list(P)
    x, y, w, h = a["bbox"]; m = max(w, h) * 0.35 + 15
    x0, y0, x1, y1 = int(max(0, x - m)), int(max(0, y - m)), int(min(img.shape[1], x + w + m)), int(min(img.shape[0], y + h + m))
    s = 520 / max(x1 - x0, y1 - y0); cr = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    jpg = base64.b64encode(cv2.imencode(".jpg", cr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
    T = lambda p: [round((p[0] - x0) * s, 1), round((p[1] - y0) * s, 1)]
    faces = []
    for k, f in enumerate(FR[hid]["faces"]):
        rng = RANGES[hid][k]; segs = []
        if rng:
            sel = [i for i, ps in E if wrap(ps - rng[0]) >= 0 and wrap(ps - rng[1]) <= 0]
            segs = [[T(P[i]), T(P[(i + 1) % len(P)])] for i in sel]
            mid = np.mean([[(P[i][0] + P[(i + 1) % len(P)][0]) / 2, (P[i][1] + P[(i + 1) % len(P)][1]) / 2] for i in sel], 0)
        else: mid = np.array(ANCHOR[(hid, k)])
        faces.append(dict(kind=f["face"], kind_ko=FACE_KO[f["face"]], psi=f["psi"], phi=f["phi"], hook=f["hook"], press=f["press"], beta=f["beta"],
                          segs=segs, mid=T(mid), manual=rng is None, **WHY[hid][k]))
    holds.append(dict(id=hid, type=a["attributes"]["hold_type"], conf=CONF[hid], img="data:image/jpeg;base64," + jpg, W=cr.shape[1], H=cr.shape[0],
                      outline=[T(p) for p in P], faces=faces, pull8=FR[hid]["pull8"], push8=FR[hid]["push8"]))

data = dict(problem="하얀색문제", image="20261026_211555.jpg", source="1026암장/8]/하얀색문제.json", face_grades=F["face_grades"], body_grades=F["body_grades"], holds=holds)
html = open(sys.argv[0].replace("build_review.py", "review_template.html"), encoding="utf-8").read().replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
open(out, "w", encoding="utf-8").write(html); print("wrote", out, round(len(html) / 1e6, 2), "MB")
