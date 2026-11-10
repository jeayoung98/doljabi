"""Frozen pretrained-encoder features for the next-move dataset (nextmove_dataset.py), static-camera videos only.

Per hold (once per video, from the frame SAM took its mask from, so the climber does not hide it):
  lab  : mean CIE Lab colour inside the hold polygon (no model; the route-colour control)
  dino : DINOv2-base CLS embedding of a square crop 1.5x the hold box (image foundation model)
Per sample (samples whose next move releases within MOVE_WITHIN_S, every SUBSAMPLE-th time step):
  V-JEPA 2 ViT-L on 16 frames spanning the CLIP_MS before t, square crop CROP statures wide around the CM at t:
  vj_global : mean of all output tokens (1024)
  vj_grid   : last time slot's 16x16 token grid, randomly projected 1024 -> PROJ (fixed seed; JL keeps distances)
  crop      : crop origin x, y and side, in statures (the frame the samples' positions use)
Outputs data/processed/_nextmove/encoders.npz. Needs transformers (V-JEPA 2, DINOv2 weights from Hugging Face).
Example: python scripts/nextmove_encoders.py --limit-videos 2   (timing check)
"""
import argparse
from collections import deque
import faulthandler
import json
from pathlib import Path
import pickle
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import av
import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from climbexp.config import ROOT, load_config
from climbexp.io_video import display_rotation, frames_at, rotate_image
from nextmove_baselines import MOVE_WITHIN_S

CLIP_MS, N_FRAMES, CROP, SIZE, PROJ, SUBSAMPLE, BATCH = 2000, 16, 1.6, 256, 128, 2, 8
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])  # ImageNet, both processors


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """(..., H, W, 3) uint8 RGB -> (..., 3, H, W) normalised fp16 on the GPU."""
    x = (torch.from_numpy(rgb).cuda().half() / 255 - torch.tensor(MEAN, device="cuda").half()) / torch.tensor(STD, device="cuda").half()
    return x.movedim(-1, -3)


def square_crop(img: np.ndarray, cx: float, cy: float, side: float, size: int) -> np.ndarray:
    """Square crop centred at (cx, cy), zero-padded outside the image, resized to size."""
    half = int(round(side / 2))
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
    x, y = int(round(cx)), int(round(cy))
    x, y = np.clip(x, 0, img.shape[1]), np.clip(y, 0, img.shape[0])
    return cv2.resize(pad[y:y + 2 * half, x:x + 2 * half], (size, size), interpolation=cv2.INTER_AREA)


def hold_features(bundle: Path, path: str, dino) -> dict:
    """hold id -> (lab (3,), dino (768,)) from each hold's mask frame."""
    holds = json.loads((bundle / "holds.json").read_text(encoding="utf-8"))
    sk = pd.read_parquet(bundle / "skeleton.parquet", columns=["frame_idx", "timestamp_ms"]).drop_duplicates("frame_idx")
    t_of = dict(zip(sk.frame_idx, sk.timestamp_ms))
    idx = sorted({h["mask_frame_idx"] for h in holds if h.get("mask_frame_idx") is not None})
    imgs = dict(zip(idx, frames_at(path, [t_of[i] for i in idx])))
    fallback = next(iter(imgs.values())) if imgs else frames_at(path, [0.0])[0]
    labs, crops = [], []
    for h in holds:
        img = imgs.get(h.get("mask_frame_idx"), fallback)
        mask = np.zeros(img.shape[:2], np.uint8)
        x0, y0, x1, y1 = h["bbox_px"]
        poly = h["polygon_px"] or [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]  # no SAM mask: the box
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[mask > 0]
        labs.append(lab.mean(0) if len(lab) else np.full(3, np.nan))
        crops.append(square_crop(img, (x0 + x1) / 2, (y0 + y1) / 2, max(1.5 * max(x1 - x0, y1 - y0), 32), 224)[..., ::-1])
    emb = []
    with torch.no_grad():
        for b in range(0, len(crops), 64):
            emb.append(dino(pixel_values=to_tensor(np.stack(crops[b:b + 64]))).pooler_output.float().cpu().numpy())
    emb = np.concatenate(emb)
    return {h["hold_id"]: (labs[k].astype(np.float32), emb[k].astype(np.float16)) for k, h in enumerate(holds)}


def clip_features(path: str, items: list[tuple[int, float, np.ndarray, float]], vjepa, proj: torch.Tensor) -> dict:
    """sample -> (global, grid, crop). items: (sample, t_ms, CM px at t, stature px), sorted by t.
    Decodes once from the first clip start to the last t, keeping CLIP_MS of half-size frames."""
    out, batch, buf = {}, [], deque()
    first = items[0][1] - CLIP_MS - 200
    k = 0

    def run():
        x = to_tensor(np.stack([b[1] for b in batch]))  # (B, T, 3, H, W)
        with torch.no_grad():
            h = vjepa(pixel_values_videos=x, skip_predictor=True).last_hidden_state  # (B, T/2*16*16, 1024)
        g = h.mean(1).float().cpu().numpy().astype(np.float16)
        grid = (h[:, -256:].float() @ proj).reshape(len(batch), 16, 16, PROJ).cpu().numpy().astype(np.float16)
        for j, (i, _, crop) in enumerate(batch):
            out[i] = (g[j], grid[j], crop)
        batch.clear()

    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(int(max(0.0, first) / 1000 / s.time_base), stream=s)
        for f in c.decode(s):
            t = f.pts * f.time_base * 1000
            if t < first:
                continue
            img = rotate_image(f.reformat(width=f.width // 2, height=f.height // 2, format="bgr24").to_ndarray(),
                               display_rotation(f, s.metadata))
            buf.append((t, img))
            while buf and buf[0][0] < t - CLIP_MS - 200:
                buf.popleft()
            while k < len(items) and items[k][1] <= t + 1:
                i, ti, cm, stature = items[k]
                times = np.array([b[0] for b in buf])
                frames = []
                for tt in ti - CLIP_MS + np.arange(1, N_FRAMES + 1) * CLIP_MS / N_FRAMES:
                    j = max(int(np.searchsorted(times, tt + 1, side="right")) - 1, 0)  # latest frame at or before tt
                    frames.append(square_crop(buf[j][1], cm[0] / 2, cm[1] / 2, CROP * stature / 2, SIZE)[..., ::-1])
                side = CROP  # statures
                batch.append((i, np.stack(frames), np.array([cm[0] / stature - side / 2, cm[1] / stature - side / 2, side], np.float32)))
                if len(batch) == BATCH:
                    run()
                k += 1
            if k == len(items):
                break
    if batch:
        run()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--limit-videos", type=int, default=0)
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    d = dict(np.load(root / "_nextmove/samples.npz"))
    holds = json.loads((root / "_nextmove/holds.json").read_text(encoding="utf-8"))
    stature = pd.read_csv(root / "_corpus/corpus_summary.csv").set_index("video_id").stature_px
    meta = {v: json.loads((root / v / "meta.json").read_text(encoding="utf-8")) for v in set(d["video"])}
    now = int(d["n_past"])
    keep = ((d["move_limb"] >= 0) & (d["move_dt_s"] <= MOVE_WITHIN_S)
            & np.array([t in holds[v] for v, t in zip(d["video"], d["move_to"])])
            & np.array([meta[v]["camera_motion"] == "static" for v in d["video"]])
            & (np.round(d["t_ms"] / int(d["step_ms"])).astype(int) % SUBSAMPLE == 0)
            & np.isfinite(d["pos"][:, now, 4]).all(1))
    videos = sorted(set(d["video"][keep]))[: a.limit_videos or None]
    print(f"{keep.sum()} samples, {len(videos)} videos")
    dino = AutoModel.from_pretrained("facebook/dinov2-base", dtype=torch.float16).cuda().eval()
    vjepa = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256", dtype=torch.float16).cuda().eval()
    proj = torch.randn(1024, PROJ, generator=torch.Generator().manual_seed(0)).cuda() / PROJ ** 0.5
    cache = root / "_nextmove/encoders_cache"  # per video, so a rerun resumes; pickles written only by this script
    cache.mkdir(exist_ok=True)
    hold_out, clip_out, t0 = {}, {}, time.time()
    for n, v in enumerate(videos):
        f = cache / f"{v}.pkl"
        if f.exists():
            hold_out[v], clips = pickle.loads(f.read_bytes())
        else:
            # a run once hung silently mid-video (no CPU, cause unknown): exit with a stack dump, rerun resumes
            faulthandler.dump_traceback_later(600, exit=True)
            path = meta[v]["source_path"]
            hold_out[v] = hold_features(root / v, path, dino)
            idx = np.where(keep & (d["video"] == v))[0]
            idx = idx[np.argsort(d["t_ms"][idx])]
            clips = clip_features(path, [(i, float(d["t_ms"][i]), d["pos"][i, now, 4] * stature[v], float(stature[v]))
                                         for i in idx], vjepa, proj)
            faulthandler.cancel_dump_traceback_later()
            f.write_bytes(pickle.dumps((hold_out[v], clips)))
        clip_out.update(clips)
        print(f"{n + 1}/{len(videos)} {v}: {len(clips)} clips, {len(hold_out[v])} holds, {time.time() - t0:.0f} s", flush=True)
    samples = np.array(sorted(clip_out))
    hv = [(v, h) for v in hold_out for h in hold_out[v]]
    np.savez(root / "_nextmove/encoders.npz", sample=samples,
             vj_global=np.stack([clip_out[i][0] for i in samples]), vj_grid=np.stack([clip_out[i][1] for i in samples]),
             crop=np.stack([clip_out[i][2] for i in samples]),
             hold_video=np.array([v for v, _ in hv]), hold_id=np.array([h for _, h in hv]),
             lab=np.stack([hold_out[v][h][0] for v, h in hv]), dino=np.stack([hold_out[v][h][1] for v, h in hv]))
    print("saved", len(samples), "samples", len(hv), "holds")


if __name__ == "__main__":
    main()
