from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

RNG = np.random.default_rng(0)


def per_unit(g: pd.DataFrame) -> pd.DataFrame:
    """One row per training seed (or per episode if only one seed): collision %, mean speed."""
    key = "run_seed" if g.run_seed.nunique() > 1 else "episode_seed"
    return g.groupby(key).agg(coll=("collided", lambda x: 100.0 * x.mean()),
                              speed=("mean_speed_mps", "mean")).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--scenario", default="far_hazard")
    ap.add_argument("--range", type=float, default=400.0)
    ap.add_argument("--test-mode", default="calibrated")
    ap.add_argument("--baseline-name", default="dqn")
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(p) for p in args.episodes], ignore_index=True)
    df = df[(df.scenario == args.scenario) & (df.range_m == args.range)]
    base = df[(df.policy == args.baseline_name) & (df.train_mode == "perfect")]
    gap_g = base[base.test_mode == args.test_mode]
    orc_g = base[base.test_mode == "perfect"]
    if gap_g.empty or orc_g.empty:
        raise SystemExit("Need the perfect-trained DQN evaluated under both 'perfect' and the test mode.")
    A, B = per_unit(gap_g), per_unit(orc_g)
    c_gap, c_orc = A.coll.mean(), B.coll.mean()
    print(f"scenario={args.scenario}  R={args.range:.0f} m  test={args.test_mode}")
    print(f"perception gap (RQ1): DQN perfect-trained  {c_orc:.1f}% (perfect)  ->  {c_gap:.1f}% ({args.test_mode})"
          f"  = +{c_gap - c_orc:.1f} points")
    if abs(c_gap - c_orc) < 1.0:
        print("WARNING: the RQ1 gap is < 1 point; 'recovered' is not meaningful. Report raw collision rates.")

    methods = (df[(df.test_mode == args.test_mode)]
               .groupby(["policy", "train_mode"]).size().index.tolist())
    rows = []
    for pol, tm in methods:
        if pol == args.baseline_name and tm == "perfect":
            continue
        X = per_unit(df[(df.policy == pol) & (df.train_mode == tm) & (df.test_mode == args.test_mode)])
        rec = (c_gap - X.coll.mean()) / (c_gap - c_orc) * 100 if c_gap != c_orc else np.nan
        boots = []
        for _ in range(args.n_boot):
            a = RNG.choice(A.coll.values, len(A)).mean()
            b = RNG.choice(B.coll.values, len(B)).mean()
            x = RNG.choice(X.coll.values, len(X)).mean()
            if a != b:
                boots.append((a - x) / (a - b) * 100)
        lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) > 100 else (np.nan, np.nan))
        rows.append({"method": pol, "train_mode": tm, "units": len(X),
                     "collision_pct": round(X.coll.mean(), 2),
                     "safety_recovered_pct": round(rec, 1), "ci_lo": round(lo, 1), "ci_hi": round(hi, 1),
                     "speed_cost_mps": round(A.speed.mean() - X.speed.mean(), 2)})
    out = pd.DataFrame(rows).sort_values("safety_recovered_pct", ascending=False)
    print(out.to_string(index=False))
    print("speed_cost_mps > 0 means the method drives slower than the perfect-trained DQN under the same perception.")


if __name__ == "__main__":
    main()
