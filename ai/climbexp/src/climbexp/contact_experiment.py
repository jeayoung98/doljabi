"""Contact-state experiment on one saved bundle; writes to <bundle>/experiments/contacts/."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .camera import IDENTITY, homography_lookup, into_reference
from .com import estimate_stature_px
from .contacts import DEFAULTS, NONE, UNKNOWN, contact_states, extract_moves, label_contacts, label_template
from .schema import LIMB_IDS

LIMB_BGR = {"LH": (255, 120, 40), "RH": (40, 40, 255), "LF": (255, 220, 0), "RF": (0, 200, 255)}


def run_contact_experiment(bundle_dir: str | Path, params: dict | None = None, video_path: str | Path | None = None,
                           holds_file: str = "holds.json", plot: bool = True) -> dict:
    """Label contacts, derive states and moves, write tables, a timeline and a label template."""
    bundle_dir = Path(bundle_dir)
    out = bundle_dir / "experiments" / "contacts"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
    holds = json.loads((bundle_dir / holds_file).read_text(encoding="utf-8"))
    skeleton = pd.read_parquet(bundle_dir / "skeleton.parquet")
    p = {**DEFAULTS, **(params or {})}
    scale = estimate_stature_px(skeleton)
    if not scale["stature_px"]:
        summary = {"status": "no_pose"}
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        return summary
    contacts = label_contacts(skeleton, holds, scale["stature_px"], p)
    # Bundles from before registration (schema 1.0) only knew static or not.
    motion = meta.get("camera_motion") or {True: "static", None: "unknown"}.get(meta["camera_static"], "moving")
    states, moves = contact_states(contacts), extract_moves(contacts)
    contacts.to_parquet(out / "contacts.parquet", index=False)
    states.to_csv(out / "states.csv", index=False)
    moves.to_csv(out / "moves.csv", index=False)
    template = out / "labels_template.csv"
    if not template.exists():  # never overwrite a template someone may be filling in
        label_template(contacts).to_csv(template, index=False, encoding="utf-8-sig")
    per_limb = {}
    for limb, part in contacts.groupby("limb"):
        v = part.hold_id
        per_limb[limb] = {"on_hold": float((~v.isin([NONE, UNKNOWN])).mean()), "none": float((v == NONE).mean()),
                          "unknown": float((v == UNKNOWN).mean()), "inferred_frames": int(part.inferred_hold.notna().sum()),
                          "holds": sorted(set(v) - {NONE, UNKNOWN})}
    real = moves[~moves.same_hold] if len(moves) else moves
    summary = {"status": "ok", "video_id": meta["video_id"], "params": p, "stature_px": scale["stature_px"],
               "camera_static": meta["camera_static"], "camera_motion": motion,
               "hold_geometry": sorted(set(contacts.hold_geometry.dropna())),
               "per_limb": per_limb, "n_states": int(len(states)),
               "state_duration_median_s": float(((states.end_ms - states.start_ms) / 1000).median()),
               "n_moves": int(len(real)), "n_regrips": int(len(moves) - len(real)),
               "n_moves_under_150ms": int((real.flight_ms < 150).sum()) if len(real) else 0,
               "warnings": ([] if motion in ("static", "registered") else
                            [f"Camera motion {motion}: hold outlines and limbs may not line up."])
               + ([] if "polygon" in set(contacts.hold_geometry.dropna()) else ["No hold outlines: distances use boxes."])}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    if plot:
        plot_timeline(contacts, out / "contact_timeline.png")
    if video_path is not None:
        write_overlay(contacts, holds, meta, Path(video_path), out / "contact_overlay.mp4",
                      homography_lookup(pd.read_parquet(bundle_dir / "camera.parquet")))
    return summary


def plot_timeline(contacts: pd.DataFrame, path: Path) -> None:
    """One row per limb; each hold a coloured bar labelled with its id; hidden = grey hatch."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 3.6), constrained_layout=True)
    cmap = plt.get_cmap("tab20")
    holds = sorted(set(contacts.hold_id) - {NONE, UNKNOWN})
    colour = {h: cmap(i % 20) for i, h in enumerate(holds)}
    for row, limb in enumerate(LIMB_IDS):
        part = contacts[contacts.limb == limb].sort_values("frame_idx")
        t = part.timestamp_ms.to_numpy() / 1000
        lab = part.hold_id.to_numpy(); inf = part.inferred_hold.to_numpy()
        start = 0
        for i in range(1, len(lab) + 1):
            if i == len(lab) or lab[i] != lab[start]:
                end_t = t[i] if i < len(t) else t[-1]
                v = lab[start]
                if v == UNKNOWN:
                    face = colour[inf[start]] if inf[start] is not None else "#dddddd"
                    ax.barh(row, end_t - t[start], left=t[start], color=face, alpha=0.35, hatch="///", edgecolor="#888", lw=0)
                elif v != NONE:
                    ax.barh(row, end_t - t[start], left=t[start], color=colour[v], edgecolor="black", lw=0.4)
                    if end_t - t[start] > 0.8:
                        ax.text((t[start] + end_t) / 2, row, v, ha="center", va="center", fontsize=7)
                start = i
    ax.set_yticks(range(4), list(LIMB_IDS)); ax.invert_yaxis()
    ax.set_xlabel("time (s)  - solid = on hold, hatched = hidden (tinted when inferred), blank = none")
    ax.set_title("Contact states", loc="left")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_overlay(contacts: pd.DataFrame, holds: list[dict], meta: dict, video: Path, path: Path,
                  to_reference=lambda frame_idx: IDENTITY) -> None:
    """Hold outlines in grey; holds in contact filled with the limb colour; limb label at its points.

    Frames are resampled into reference px (stabilised) when the camera was registered.
    """
    import cv2

    from .io_video import iter_frames

    w, h = meta["width"], meta["height"]
    shapes = {hold["hold_id"]: np.rint(hold["polygon_px"] if hold.get("polygon_px") else
                                       [[hold["bbox_px"][0], hold["bbox_px"][1]], [hold["bbox_px"][2], hold["bbox_px"][1]],
                                        [hold["bbox_px"][2], hold["bbox_px"][3]], [hold["bbox_px"][0], hold["bbox_px"][3]]]).astype(np.int32)
              for hold in holds}
    by_frame = {f: part for f, part in contacts.groupby("frame_idx")}
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), meta.get("fps_nominal") or 30, (w // 2, h // 2))
    try:
        for decoded in iter_frames(video):
            frame = into_reference(decoded.image, to_reference(decoded.frame_idx))
            cv2.polylines(frame, list(shapes.values()), True, (170, 170, 170), 1)
            part = by_frame.get(decoded.frame_idx)
            if part is not None:
                fill = frame.copy()
                lines = []
                for row in part.itertuples():
                    hold = row.hold_id if row.hold_id not in (NONE, UNKNOWN) else row.inferred_hold
                    if hold:
                        cv2.fillPoly(fill, [shapes[hold]], LIMB_BGR[row.limb])
                        cv2.polylines(frame, [shapes[hold]], True, LIMB_BGR[row.limb], 3)
                    lines.append(f"{row.limb} {row.hold_id}{'(' + row.inferred_hold + ')' if row.inferred_hold else ''}")
                frame = cv2.addWeighted(fill, 0.4, frame, 0.6, 0)
                for k, text in enumerate([f"t={part.timestamp_ms.iloc[0] / 1000:5.1f}s"] + lines):
                    for colour, thick in (((0, 0, 0), 6), ((255, 255, 255), 2)):
                        cv2.putText(frame, text, (30, 60 + 50 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.3, colour, thick)
            writer.write(cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    finally:
        writer.release()
