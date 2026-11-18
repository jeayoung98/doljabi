"""The 18 new test v3 videos: put their clicked holds and problem numbers into run/, and a page to check by eye that
none is a problem the model trained on (11/13, S15P31A203-470).

The automatic matcher (1113_split-cleanup/group_new.py holdclick_v3new) found no training problem for any of them, but
it cannot match the same problem filmed from another distance or angle (469: W39 black). So a person looks:
each new video beside every TRAINING video whose problem colour is the same.
  merge: run/holds_route.json, holds_route_regions.json, problems.json get the 18 videos (backups *_before_new18.json).
         Each new video is a problem of its own (group_new: no pair of them is the same problem); the wall is the
         matched wall if group_new found one, else a new wall.
  page : run/problem_check/v3new.html (served from the label-pose folder, port 8774: /run/problem_check/v3new.html)
Run from Desktop/label-pose-20261106 (json only): python -I <this file> [merge]     (without "merge": the page only)
"""
import sys, json, shutil, pathlib, collections

RUN, NEW = pathlib.Path("run"), pathlib.Path("holdclick_v3new")
rd = lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
S, SR, G = rd(NEW / "holds_route.json"), rd(NEW / "holds_route_regions.json"), rd(RUN / "group_new_v3new.json")
R, RR, PJ = rd(RUN / "holds_route.json"), rd(RUN / "holds_route_regions.json"), rd(RUN / "problems.json")
P = PJ["videos"]
assert all(x.get("done") for x in S.values()) and len(S) == 18 and not any(g["problems"] for g in G.values())

if "merge" in sys.argv:
    assert not set(S) & (set(R) | set(P)), "already merged"
    for f in ("holds_route", "holds_route_regions", "problems"): shutil.copy(RUN / f"{f}.json", RUN / f"{f}_before_new18.json")
    np_, nw = (max(int(x[k][1:]) for x in P.values()) for k in ("problem", "wall"))
    for v in S:
        np_ += 1; w = G[v]["walls"][0] if G[v]["walls"] else None
        if w is None: nw += 1; w = f"W{nw}"
        R[v], RR[v], P[v] = S[v], SR[v], dict(wall=w, problem=f"P{np_:03d}", colour=(S[v].get("color") or "").strip())
    for f, x in (("holds_route", R), ("holds_route_regions", RR), ("problems", PJ)):
        (RUN / f"{f}.json").write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
    print("merged:", {v: (P[v]["problem"], P[v]["wall"]) for v in S})

out = set().union(*(set((RUN / f).read_text().split()) for f in ("test_v2_videos.txt", "test_v2_excluded.txt", "test_v3_videos.txt", "train_dropped.txt")))
img = {}
for d in ("holdclick", "holdclick_train", "holdclick_new", "holdclick_new2", "holdclick_new3", "holdclick_noprob"):
    for f in pathlib.Path(d).glob("regions_v*.jpg"): img.setdefault(f.stem[8:], f"/{d}/{f.name}")
train = collections.defaultdict(list)
for v, x in P.items():
    if v not in out and v not in S and v in img: train[(x.get("colour") or "").strip()].append((x["problem"], x["wall"], v))
h = ["<meta charset=utf-8><title>v3 new 18</title><style>body{font:14px sans-serif;background:#111;color:#ddd}img{height:330px;margin:2px}"
     ".n{border:3px solid #fc0}.r{display:flex;overflow-x:auto;align-items:flex-end}figure{margin:2px;text-align:center}hr{border-color:#444}</style>",
     "<h2>테스트 v3 새 영상 18개 (노란 테두리) 옆에 같은 색의 학습 영상 전부. 같은 문제가 있으면 영상 번호를 알려 주세요.</h2>"]
for v in S:
    c = (S[v].get("color") or "").strip(); t = sorted(train[c])
    h.append(f"<hr><b>{v}</b> 색 {c} · 같은 색 학습 영상 {len(t)}개 ({len({p for p, _, _ in t})}문제)<div class=r><figure><img class=n src=/{NEW.name}/regions_{v}.jpg><figcaption>{v}</figcaption></figure>"
             + "".join(f"<figure><img loading=lazy src={img[o]}><figcaption>{p} {w}<br>{o}</figcaption></figure>" for p, w, o in t) + "</div>")
(RUN / "problem_check" / "v3new.html").write_text("\n".join(h), encoding="utf-8")
print("page: /run/problem_check/v3new.html;", {(S[v].get("color") or "").strip(): len(train[(S[v].get("color") or "").strip()]) for v in S})
