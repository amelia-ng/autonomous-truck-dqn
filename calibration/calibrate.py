
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent

# ASSUMPTIONS for the perception model
P_NEAR = 0.95  # detection probability in the 0-50 m bin
TAIL_DET_FACTOR = 0.5  #  P_det at 400 m = TAIL_DET_FACTOR * P_det(last bin centre)
LAT_ANGLE_STD_RAD = 0.002  #lateral error grows as d * 0.002 rad (0.4 m at 200 m)
VEL_STD_A, VEL_STD_B = 0.3, 0.005  # sigma_v(d) = a + b*d  [m/s]
TRACKER_MAX_AGE_S = 1.5  # keep a missed object alive for up to 1.5 s
MAX_RANGE_M = 450.0   # grid extends to 450 m (largest sensing range R = 400 m + margin)

# Which paper models define each perception profile.
PROFILES = {
    # Main "Calibrated" condition: best fused detector + best (stereo) depth error as a
    # conservative proxy for localisation error (the paper reports no LiDAR localisation error by range).
    "calibrated": {"detection_model": "BEVFusion", "depth_model": "BridgeDepth"},
    # "Pessimistic" condition: camera-only detector + surround-camera depth error.
    "pessimistic": {"detection_model": "Far3D", "depth_model": "MapAnything"},
}


def bin_centre(lo: float, hi: float) -> float:
    return 0.5 * (lo + hi)


def detection_table(df: pd.DataFrame, model: str) -> tuple[list[float], list[float]]:
    rows = df[(df.kind == "detection_map") & (df.model == model)].sort_values("bin_lo_m")
    if rows.empty:
        raise ValueError(f"No detection rows for model {model}")
    near = rows.iloc[0].value
    d = [bin_centre(r.bin_lo_m, r.bin_hi_m) for r in rows.itertuples()]
    p = [P_NEAR * r.value / near for r in rows.itertuples()]
    # anchor at 0 m and extrapolate the tail to MAX_RANGE_M
    d_tab = [0.0] + d + [400.0, MAX_RANGE_M]
    p_tail = TAIL_DET_FACTOR * p[-1]
    p_tab = [p[0]] + p + [p_tail, p_tail * 0.8]
    p_tab = list(np.minimum.accumulate(np.clip(p_tab, 0.0, 1.0)))  # enforce non-increasing
    return d_tab, p_tab


def noise_table(df: pd.DataFrame, model: str) -> tuple[list[float], list[float]]:
    rows = df[(df.kind == "depth_mae") & (df.model == model)].sort_values("bin_lo_m")
    if rows.empty:
        raise ValueError(f"No depth rows for model {model}")
    d = [bin_centre(r.bin_lo_m, r.bin_hi_m) for r in rows.itertuples()]
    s = [r.value * np.sqrt(np.pi / 2.0) for r in rows.itertuples()]
    # linear extrapolation of the last segment out to MAX_RANGE_M; small value at 0 m
    slope = (s[-1] - s[-2]) / (d[-1] - d[-2])
    d_tab = [0.0] + d + [MAX_RANGE_M]
    s_tab = [0.5 * s[0]] + s + [s[-1] + slope * (MAX_RANGE_M - d[-1])]
    return d_tab, list(np.maximum.accumulate(s_tab))  # enforce non-decreasing


def logistic(d, d50, kappa, p_max):
    return p_max / (1.0 + np.exp(kappa * (d - d50)))


def fit_logistic(d: list[float], p: list[float]) -> dict:
    d_arr, p_arr = np.array(d[1:-2]), np.array(p[1:-2])  # data points only, no anchors
    try:
        popt, _ = curve_fit(lambda x, d50, k: logistic(x, d50, k, P_NEAR), d_arr, p_arr,
                            p0=[150.0, 0.02], bounds=([0.0, 1e-4], [2000.0, 1.0]), maxfev=20000)
        pred = logistic(d_arr, *popt, P_NEAR)
        ss_res = float(np.sum((p_arr - pred) ** 2))
        ss_tot = float(np.sum((p_arr - p_arr.mean()) ** 2)) or 1e-12
        return {"d50_m": float(popt[0]), "kappa_per_m": float(popt[1]), "r2": 1 - ss_res / ss_tot}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", default=str(HERE / "truckdrive_bins.csv"))
    ap.add_argument("--out", default=str(HERE / "calibration.json"))
    ap.add_argument("--plot", default=str(HERE / "error_model.png"))
    args = ap.parse_args()

    df = pd.read_csv(args.bins)
    out = {
        "source": "TruckDrive (Ghilotti et al., CVPR 2026), Tables 4 and 6: see truckdrive_bins.csv",
        "assumptions": {
            "P_NEAR": P_NEAR, "TAIL_DET_FACTOR": TAIL_DET_FACTOR,
            "LAT_ANGLE_STD_RAD": LAT_ANGLE_STD_RAD, "VEL_STD": [VEL_STD_A, VEL_STD_B],
            "mAP_ratio_as_detection_proxy": True, "sigma_from_MAE": "sigma = MAE*sqrt(pi/2)",
        },
        "tracker_max_age_s": TRACKER_MAX_AGE_S,
        "profiles": {},
    }
    for name, spec in PROFILES.items():
        d_det, p_det = detection_table(df, spec["detection_model"])
        d_sig, s_sig = noise_table(df, spec["depth_model"])
        out["profiles"][name] = {
            **spec,
            "detection": {"d_m": d_det, "p": [round(x, 4) for x in p_det]},
            "sigma_long": {"d_m": d_sig, "sigma_m": [round(x, 3) for x in s_sig]},
            "lat_angle_std_rad": LAT_ANGLE_STD_RAD,
            "vel_std": {"a": VEL_STD_A, "b": VEL_STD_B},
            "logistic_fit_report": fit_logistic(d_det, p_det),
        }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    for name, prof in out["profiles"].items():
        print(f"  {name:12s} logistic fit: {prof['logistic_fit_report']}")

    # Figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = np.linspace(0, 400, 401)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, prof in out["profiles"].items():
        det, sig = prof["detection"], prof["sigma_long"]
        axes[0].plot(grid, np.interp(grid, det["d_m"], det["p"]), label=f"{name} ({prof['detection_model']})")
        axes[0].scatter(det["d_m"][1:-2], det["p"][1:-2], s=18)
        axes[1].plot(grid, np.interp(grid, sig["d_m"], sig["sigma_m"]), label=f"{name} ({prof['depth_model']})")
        axes[1].scatter(sig["d_m"][1:-1], sig["sigma_m"][1:-1], s=18)
    for ax in axes:
        ax.axvline(150, color="grey", ls=":", lw=1)
        ax.set_xlabel("distance d [m]")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("detection probability P_det(d)")
    axes[1].set_ylabel("longitudinal noise sigma_x(d) [m]")
    axes[0].set_title("Detection vs range (dots = TruckDrive bins)")
    axes[1].set_title("Position noise vs range (dots = TruckDrive bins)")
    fig.tight_layout()
    fig.savefig(args.plot, dpi=150)
    print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
