"""CM noise inside still stances (static-camera videos): spectrum, band RMS and filtered acceleration.

Inside a stance every visible limb is still, so the true CM only sways slowly (< 1 Hz, tiny
acceleration); what the 2D CM track does above that is pose-estimation noise. For each stance's
longest reliable run (reliability >= 0.6, >= 1 s) the image-plane CM (x, y) is converted to cm
with the estimated stature (stature_px = 1.72 m, an average climber: no measured heights), and:
  - band RMS from the periodogram (linear detrend, Hann): < 1, 1-4, 4-8, 8-15 Hz;
  - equivalent white-noise sigma: the sigma a flat spectrum would need for the 4-15 Hz power;
  - outlier share: frames more than 3 cm from a 5-frame running median;
  - acceleration RMS (g, per axis) after a zero-lag 4th-order Butterworth at 4/6/8 Hz, inner part
    only (0.2 s trimmed at both ends), raw and after the 5-frame median despike dynamics.py uses.
Wall-normal depth is not observed in 2D and is not measured here.

Example: python scripts/com_noise_spectrum.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, medfilt, periodogram

from climbexp.config import ROOT, load_config

STATURE_CM = 172.0
BANDS = ((0.0, 1.0), (1.0, 4.0), (4.0, 8.0), (8.0, 15.0))
CUTOFFS = (4, 6, 8)
G = 981.0  # cm/s^2


def longest_run(mask: np.ndarray) -> slice:
    best, start = (0, 0), None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            best = max(best, (i - start, start))
            start = None
    return slice(best[1], best[1] + best[0])


def accel_rms(v: np.ndarray, fs: float, fc: float, trim: int) -> float:
    b, a = butter(2, fc / (fs / 2))  # filtfilt doubles it: 4th order, zero lag
    acc = np.gradient(np.gradient(filtfilt(b, a, v), 1 / fs), 1 / fs)
    return float(np.sqrt(np.mean(acc[trim:-trim] ** 2)) / G)


def stance_rows(vid: str, com: pd.DataFrame, stances: pd.DataFrame, stature_px: float) -> list[dict]:
    com = com.sort_values("frame_idx").set_index("frame_idx")
    fs = 1000 / np.median(np.diff(com.timestamp_ms))
    rows = []
    for st in stances.itertuples():
        seg = com.loc[st.start_frame:st.end_frame]
        run = seg.iloc[longest_run((seg.reliability >= 0.6).to_numpy() & seg.com_x_px.notna().to_numpy())]
        if len(run) < max(fs, 20):
            continue
        row = {"video_id": vid, "stance_id": st.stance_id, "fs": fs, "n": len(run), "duration_s": len(run) / fs}
        trim = int(round(0.2 * fs))
        for axis in ("x", "y"):
            v = run[f"com_{axis}_px"].to_numpy() / stature_px * STATURE_CM
            k = 5 if fs < 45 else 9  # ~0.15 s, as dynamics.py
            row[f"outlier_{axis}"] = float(np.mean(np.abs(v - medfilt(v, k)) > 3.0))
            f, p = periodogram(v, fs, window="hann", detrend="linear")
            for lo, hi in BANDS:
                sel = (f >= lo) & (f < hi) & (f > 0)
                row[f"band_{lo:g}_{hi:g}_{axis}"] = float(np.sqrt(p[sel].sum() * (f[1] - f[0]))) if sel.any() else np.nan
            hf = (f >= 4) & (f <= 15)
            row[f"white_sigma_{axis}"] = float(np.sqrt(np.mean(p[hf]) * fs / 2))
            for name, series in (("raw", v), ("despiked", medfilt(v, k))):
                for fc in CUTOFFS:
                    row[f"acc_{name}_{fc}_{axis}"] = accel_rms(series, fs, fc, trim)
        rows.append(row)
    return rows


def main() -> None:
    root = Path(load_config(ROOT / "configs/default.yaml")["paths"]["output_dir"])
    corpus = root / "_corpus"
    stances = pd.read_csv(corpus / "stances.csv")
    summary = pd.read_csv(corpus / "corpus_summary.csv", encoding="utf-8-sig").set_index("video_id")
    static = summary.index[(summary.camera_motion == "static") & summary.stature_px.notna()]
    rows = []
    for vid in static:
        path = root / vid / "experiments/com/com.parquet"
        if path.exists():
            rows += stance_rows(vid, pd.read_parquet(path), stances[stances.video_id == vid], summary.loc[vid, "stature_px"])
    df = pd.DataFrame(rows)
    df.to_csv(corpus / "com_noise_stances.csv", index=False)
    # Per-axis means across stances, weighted by duration (power-averaged for RMS values).
    w = df.duration_s / df.duration_s.sum()
    def pooled(col):
        return float(np.sqrt((w * (df[f"{col}_x"] ** 2 + df[f"{col}_y"] ** 2) / 2).sum()))
    out = {"stances": len(df), "videos": df.video_id.nunique(), "median_duration_s": df.duration_s.median(),
           "fps_values": sorted(df.fs.round().unique().tolist())}
    out.update({f"band_{lo:g}-{hi:g}Hz_cm": pooled(f"band_{lo:g}_{hi:g}") for lo, hi in BANDS})
    out["white_sigma_4-15Hz_cm"] = pooled("white_sigma")
    out["outlier_share"] = float((w * (df.outlier_x + df.outlier_y) / 2).sum())
    for name in ("raw", "despiked"):
        for fc in CUTOFFS:
            out[f"acc_{name}_BW{fc}Hz_g"] = pooled(f"acc_{name}_{fc}")
    s = pd.Series(out)
    s.to_csv(corpus / "com_noise_summary.csv", header=["value"])
    print(s.to_string())
    print("\nper-stance spread (x/y averaged): p10 / median / p90")
    for col in ["white_sigma", "band_4_8", "acc_despiked_6"]:
        v = (df[f"{col}_x"] + df[f"{col}_y"]) / 2
        print(f"  {col}: {v.quantile(0.1):.3f} / {v.median():.3f} / {v.quantile(0.9):.3f}")
    print(f"\nWrote {corpus / 'com_noise_stances.csv'} and com_noise_summary.csv")


if __name__ == "__main__":
    main()
