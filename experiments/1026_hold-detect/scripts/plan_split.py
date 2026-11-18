"""검출용 데이터 나눔 계획 (확인 2용). 데이터셋 파일은 쓰지 않고 계획 CSV 와 요약만 만든다.

- find_duplicates.py 가 만든 pairs.csv 에서 유사도 >= SAME 인 짝을 같은 묶음으로 잇는다.
- 가장 큰 묶음(4분할 제품 사진 덩어리)은 train 전용.
- 나머지 묶음에서 출처(v2 / ascent) 비율대로 약 VALID_TARGET 장을 묶음 단위로 valid 에 넣는다.
- 전체 사진끼리 유사도 >= EXACT 인 짝은 '같은 사진 후보'로 표시만 한다 (지우지 않음).

실행: .venv\\Scripts\\python.exe scripts\\plan_split.py
"""
import csv
import glob
import os
import random
import sys

sys.stdout.reconfigure(encoding="utf-8")

SOURCES = {
    "v2": "C:/ssafy/ai/datasets/orackgarock_v2",
    "ascent": "C:/ssafy/ai/datasets/ascent-spraywall",
}
CLASS_MAP = {  # 원래 클래스 번호 -> 0 hold / 1 volume
    "v2": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 1},   # Crimp Jug Pinch Poket Sloper -> hold, Volum -> volume
    "ascent": {0: 0, 1: 1},                        # hold, volume
}
CACHE = "C:/ssafy/ai/datasets/_cache/dedup"
SAME = 0.97
EXACT = 0.99
VALID_TARGET = 100
SEED = 42


def longpath(p):
    return "\\\\?\\" + os.path.abspath(p) if os.name == "nt" else p


def main():
    recs, key2i = [], {}
    for src, root in SOURCES.items():
        for split in ("train", "valid", "test"):
            for f in sorted(glob.glob(os.path.join(root, split, "images", "*"))):
                key2i[(src, split, os.path.basename(f))] = len(recs)
                lbl = os.path.join(root, split, "labels", os.path.splitext(os.path.basename(f))[0] + ".txt")
                n = [0, 0]
                if os.path.exists(longpath(lbl)):
                    for line in open(longpath(lbl), encoding="utf-8"):
                        p = line.split()
                        if p:
                            n[CLASS_MAP[src][int(p[0])]] += 1
                recs.append({"src": src, "split": split, "file": os.path.basename(f), "hold": n[0], "volume": n[1]})

    parent = list(range(len(recs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    exact = []
    with open(os.path.join(CACHE, "pairs.csv"), encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            v = float(row["sim"])
            if v < SAME:
                continue
            a = key2i[(row["src_a"], row["split_a"], row["file_a"])]
            b = key2i[(row["src_b"], row["split_b"], row["file_b"])]
            parent[find(a)] = find(b)
            if v >= EXACT and row["kind_a"] == "whole" and row["kind_b"] == "whole":
                exact.append((a, b, v))

    groups = {}
    for i in range(len(recs)):
        groups.setdefault(find(i), []).append(i)
    giant = max(groups.values(), key=len)
    rest = [g for g in groups.values() if g is not giant]

    new_split = {i: "train" for i in range(len(recs))}
    pool = {s: [g for g in rest if recs[g[0]]["src"] == s] for s in SOURCES}
    n_pool = sum(len(g) for gs in pool.values() for g in gs)
    rng = random.Random(SEED)
    for s, gs in pool.items():
        target = round(VALID_TARGET * sum(len(g) for g in gs) / n_pool)
        rng.shuffle(gs)
        got = 0
        for g in gs:
            if got >= target:
                break
            for i in g:
                new_split[i] = "valid"
            got += len(g)

    gid = {}
    for k, g in enumerate(sorted(groups.values(), key=len, reverse=True)):
        for i in g:
            gid[i] = k
    with open(os.path.join(CACHE, "split_plan.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["src", "orig_split", "file", "group", "group_size", "new_split", "hold", "volume", "same_photo_candidate"])
        exact_ids = {b for _, b, _ in exact}
        for i, r in enumerate(recs):
            w.writerow([r["src"], r["split"], r["file"], gid[i], len(groups[find(i)]), new_split[i],
                        r["hold"], r["volume"], "Y" if i in exact_ids else ""])

    print(f"전체 {len(recs)}장 | 묶음 {len(groups)}개 (2장 이상 {sum(len(g) > 1 for g in groups.values())}개)"
          f" | 가장 큰 묶음 {len(giant)}장 (출처: {set(recs[i]['src'] for i in giant)})")
    print(f"거대 묶음 밖 사진 {n_pool}장:", {s: sum(len(g) for g in gs) for s, gs in pool.items()})
    print("\n[나눔별]  사진 | v2 / ascent | hold 라벨 | volume 라벨")
    for sp in ("train", "valid"):
        ids = [i for i in range(len(recs)) if new_split[i] == sp]
        print(f"  {sp:5s} {len(ids):5d} | {sum(recs[i]['src'] == 'v2' for i in ids):4d} / "
              f"{sum(recs[i]['src'] == 'ascent' for i in ids):3d} | {sum(recs[i]['hold'] for i in ids):6d} | "
              f"{sum(recs[i]['volume'] for i in ids):5d}")
    tr_giant = len(giant)
    print(f"  (train 중 거대 묶음 {tr_giant}장, 그 밖 {sum(1 for i in new_split if new_split[i] == 'train') - tr_giant}장)")
    print(f"\n같은 사진 후보(전체끼리 유사도 >= {EXACT}): {len(exact)}쌍 —",
          {f"{recs[a]['src']}-{recs[b]['src']}": 0 for a, b, _ in exact} and
          sorted({f"{recs[a]['src']}-{recs[b]['src']}" for a, b, _ in exact}))
    for a, b, v in exact[:20]:
        print(f"  {v:.3f}  {recs[a]['src']}/{recs[a]['split']}/{recs[a]['file'][:40]}  ~  {recs[b]['split']}/{recs[b]['file'][:40]}"
              f"  -> 둘 다 {new_split[a]}/{new_split[b]}")
    print("\n계획 파일:", os.path.join(CACHE, "split_plan.csv"))


if __name__ == "__main__":
    main()
