"""오픈데이터에서 중복 후보 사진 짝을 찾는다.

- 사진마다 ImageNet 사전학습 ResNet50 특징 벡터를 뽑고, 코사인 유사도로 비슷한 짝을 찾는다.
- 640x640 사진(4분할 모자이크일 수 있음)은 네 칸도 따로 비교한다.
- 좌우 반전된 중복도 잡도록 반전본과의 유사도 중 큰 값을 쓴다.
- 원본 데이터셋 폴더는 읽기만 한다.

두 가지 묶음:
- detect (기본값, 확인 1용): orackgarock_v2 + ascent-spraywall -> datasets/_cache/dedup
  전체-전체, 칸-칸만 비교한다.
- type (11/04, 종류 크롭 나눔용): 종류 라벨이 있는 5개 -> datasets/_cache/dedup_type
  v2 콜라주의 한 칸이 다른 데이터셋의 원본 사진일 수 있어서 칸-전체도 비교한다.

실행: .venv\\Scripts\\python.exe scripts\\find_duplicates.py [detect|type]
"""
import csv
import glob
import os
import sys

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw

sys.stdout.reconfigure(encoding="utf-8")

SETS = {
    "detect": ({"v2": "C:/ssafy/ai/datasets/orackgarock_v2",
                "ascent": "C:/ssafy/ai/datasets/ascent-spraywall"},
               "C:/ssafy/ai/datasets/_cache/dedup", False),
    "type": ({"v2": "C:/ssafy/ai/datasets/orackgarock_v2",
              "orack": "C:/ssafy/ai/datasets/orackgarock",
              "cai": "C:/ssafy/ai/datasets/climbing-ai-dataset",
              "cseg": "C:/ssafy/ai/datasets/climbing-segmentation",
              "test1": "C:/ssafy/ai/datasets/test-1"},
             "C:/ssafy/ai/datasets/_cache/dedup_type", True),
}
SET_NAME = sys.argv[1] if len(sys.argv) > 1 else "detect"
SOURCES, OUT, CROSS_KIND = SETS[SET_NAME]
MIN_SIM = 0.85                                   # 이보다 낮은 짝은 버린다
THRESHOLDS = [0.99, 0.97, 0.95, 0.93, 0.90, 0.85]
BANDS = [(0.99, 1.01), (0.97, 0.99), (0.95, 0.97), (0.93, 0.95), (0.90, 0.93), (0.85, 0.90)]
PER_BAND = 5


def longpath(p):
    """윈도우 경로 길이 제한(260자)을 넘는 파일 이름도 열 수 있게 한다."""
    return "\\\\?\\" + os.path.abspath(p) if os.name == "nt" else p


def list_images():
    recs = []
    for src, root in SOURCES.items():
        for split in ("train", "valid", "test"):
            for f in sorted(glob.glob(os.path.join(root, split, "images", "*"))):
                with Image.open(longpath(f)) as im:
                    w, h = im.size
                recs.append({"src": src, "split": split, "path": f, "w": w, "h": h})
    return recs


def crops_of(im):
    """사진 전체 + (640x640 이면) 4분할 칸."""
    out = [("whole", im)]
    if im.size == (640, 640):
        for name, box in (("q0", (0, 0, 320, 320)), ("q1", (320, 0, 640, 320)),
                          ("q2", (0, 320, 320, 640)), ("q3", (320, 320, 640, 640))):
            out.append((name, im.crop(box)))
    return out


@torch.no_grad()
def embed(images, model, dev):
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    x = torch.stack([torch.from_numpy(np.asarray(i.resize((224, 224)), dtype=np.float32) / 255).permute(2, 0, 1)
                     for i in images]).to(dev)
    x = (x - mean) / std
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
        f = model(x).float()
        ff = model(torch.flip(x, dims=[3])).float()
    return f, ff


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    recs = list_images()
    print(f"사진 {len(recs)}장:", {s: sum(r['src'] == s for r in recs) for s in SOURCES},
          "| 640x640:", sum((r["w"], r["h"]) == (640, 640) for r in recs))

    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    model = torchvision.models.resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(dev)

    owner, kind, feats, feats_flip = [], [], [], []      # 칸마다: 어느 사진(인덱스), whole/q0~q3
    batch, meta = [], []
    for i, r in enumerate(recs):
        with Image.open(longpath(r["path"])) as im:
            im = im.convert("RGB")
            for k, c in crops_of(im):
                batch.append(c.copy())
                meta.append((i, k))
        if len(batch) >= 128 or i == len(recs) - 1:
            f, ff = embed(batch, model, dev)
            feats.append(f.cpu()); feats_flip.append(ff.cpu())
            owner += [m[0] for m in meta]; kind += [m[1] for m in meta]
            batch, meta = [], []
        if (i + 1) % 500 == 0:
            print(f"  특징 계산 {i + 1}/{len(recs)}", flush=True)
    F = torch.cat(feats).to(dev)
    FF = torch.cat(feats_flip).to(dev)
    # ReLU 뒤 특징은 전부 양수라 서로 다른 사진도 유사도가 높게 나온다 → 전체 평균을 빼고 정규화
    mu = torch.cat([F, FF]).mean(dim=0, keepdim=True)
    F = torch.nn.functional.normalize(F - mu, dim=1)
    FF = torch.nn.functional.normalize(FF - mu, dim=1)
    owner_t = torch.tensor(owner, device=dev)
    is_whole = torch.tensor([k == "whole" for k in kind], device=dev)
    print("칸 수(전체+4분할):", len(owner))

    # detect: 같은 종류끼리만 비교(전체-전체, 칸-칸). type: 칸-전체도 비교(CROSS_KIND).
    best = {}   # (i, j) -> (sim, kind_a, kind_b)
    whole_idx = torch.nonzero(is_whole).squeeze(1)
    quad_idx = torch.nonzero(~is_whole).squeeze(1)
    jobs = [(whole_idx, whole_idx, "whole"), (quad_idx, quad_idx, "quad")]
    if CROSS_KIND:
        jobs.append((quad_idx, whole_idx, "quad-whole"))
    for row_idx, col_idx, label in jobs:
        if len(row_idx) == 0 or len(col_idx) == 0:
            continue
        B, BF = F[col_idx], FF[col_idx]
        for s in range(0, len(row_idx), 1024):
            a = F[row_idx[s:s + 1024]]
            sim = torch.maximum(a @ B.T, a @ BF.T)                     # 반전 중복도 잡기
            rows, cols = torch.nonzero(sim >= MIN_SIM, as_tuple=True)
            for r_, c_ in zip(rows.tolist(), cols.tolist()):
                gi, gj = row_idx[s + r_].item(), col_idx[c_].item()
                pi, pj = owner[gi], owner[gj]
                if pi == pj:                                            # 같은 사진끼리는 제외
                    continue
                if pi > pj:                                             # (작은 번호, 큰 번호) 로 맞춘다
                    pi, pj, gi, gj = pj, pi, gj, gi
                v = sim[r_, c_].item()
                if (pi, pj) not in best or v > best[(pi, pj)][0]:
                    best[(pi, pj)] = (v, kind[gi], kind[gj])
        print(f"  {label} 비교 끝")

    pairs = sorted(((v, i, j, ka, kb) for (i, j), (v, ka, kb) in best.items()), reverse=True)
    with open(os.path.join(OUT, "pairs.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["sim", "kind_a", "src_a", "split_a", "file_a", "kind_b", "src_b", "split_b", "file_b"])
        for v, i, j, ka, kb in pairs:
            w.writerow([f"{v:.4f}", ka, recs[i]["src"], recs[i]["split"], os.path.basename(recs[i]["path"]),
                        kb, recs[j]["src"], recs[j]["split"], os.path.basename(recs[j]["path"])])

    # 기준값별 짝 수, 사진 수, 묶음 수
    print("\n[기준값별] 짝 수 (전체끼리 / 칸끼리) | 출처 조합 | 원래 나눔이 다른 짝 | 묶음 수 · 가장 큰 묶음")
    for t in THRESHOLDS:
        sel = [p for p in pairs if p[0] >= t]
        n_whole = sum(p[3] == "whole" for p in sel)
        combo = {}
        for p in sel:
            key = "-".join(sorted((recs[p[1]]["src"], recs[p[2]]["src"])))
            combo[key] = combo.get(key, 0) + 1
        cross = sum(recs[p[1]]["split"] != recs[p[2]]["split"] for p in sel)
        parent = list(range(len(recs)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for p in sel:
            parent[find(p[1])] = find(p[2])
        sizes = {}
        for x in range(len(recs)):
            sizes[find(x)] = sizes.get(find(x), 0) + 1
        multi = [s for s in sizes.values() if s > 1]
        print(f"  ≥{t:.2f}: {len(sel):5d}쌍 ({n_whole} / {len(sel) - n_whole}) | {combo} | 나눔 다름 {cross}"
              f" | 2장 이상 묶음 {len(multi)}개, 묶인 사진 {sum(multi)}장, 가장 큰 묶음 {max(multi) if multi else 0}장")

    # 확인 1 그림: 구간마다 5쌍씩, 점수 높은 순
    chosen = []
    for lo, hi in BANDS:
        band = [p for p in pairs if lo <= p[0] < hi]
        if band:
            step = max(1, len(band) // PER_BAND)
            chosen += band[::step][:PER_BAND]
    cell, cap = 220, 34
    sheet = Image.new("RGB", (cell * 2 + 30, (cell + cap) * len(chosen)), "white")
    draw = ImageDraw.Draw(sheet)
    boxes = {"q0": (0, 0, 320, 320), "q1": (320, 0, 640, 320), "q2": (0, 320, 320, 640), "q3": (320, 320, 640, 640)}
    for n, (v, i, j, ka, kb) in enumerate(chosen):
        y = n * (cell + cap)
        for col, (idx, k) in enumerate(((i, ka), (j, kb))):
            with Image.open(longpath(recs[idx]["path"])) as im:
                im = im.convert("RGB")
                if k != "whole":
                    im = im.crop(boxes[k])
                im.thumbnail((cell, cell))
                sheet.paste(im, (col * (cell + 30), y + cap))
        a, b = recs[i], recs[j]
        draw.text((4, y + 2), f"#{n + 1}  sim {v:.3f}  [{ka} vs {kb}]", fill="black")
        draw.text((4, y + 16), f"{a['src']}/{a['split']}  vs  {b['src']}/{b['split']}", fill="gray")
        draw.line((0, y, sheet.width, y), fill="black")
    path = os.path.join(OUT, "check1_pairs.jpg")
    sheet.save(path, quality=90)
    print("\n비교 그림:", path, f"({len(chosen)}쌍)")
    print("전체 짝 목록:", os.path.join(OUT, "pairs.csv"), f"({len(pairs)}쌍, 유사도 ≥{MIN_SIM})")


if __name__ == "__main__":
    main()
