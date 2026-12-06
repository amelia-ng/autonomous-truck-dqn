from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

KEYS = ["policy", "train_mode", "test_mode", "range_m", "noise_scale", "scenario"]
RNG = np.random.default_rng(0)


def per_unit_metrics(df: pd.DataFrame) -> dict:
    km = df.distance_km.clip(lower=1e-6).sum()
    rd = pd.to_numeric(df.reaction_distance_m, errors="coerce")
    return {
        "collisions_per_100km": 100.0 * df.collided.sum() / km,
        "collision_rate_pct": 100.0 * df.collided.mean(),
        "near_miss_pct": 100.0 * df.near_miss.mean(),
        "hard_brakes_per_100km": 100.0 * df.hard_brakes.sum() / km,
        "lane_changes_per_100km": 100.0 * df.lane_changes.sum() / km,
        "mean_speed_mps": df.mean_speed_mps.mean(),
        "reaction_distance_m": rd.median(),
        "fallback_pct": 100.0 * df.fallback_steps.sum() / max(df.steps.sum(), 1) if "fallback_steps" in df else np.nan,
        "fallback_near_hazard_pct": (100.0 * df.fallback_near_hazard_steps.sum() / df.near_hazard_steps.sum()
                                     if "near_hazard_steps" in df and df.near_hazard_steps.sum() > 0 else np.nan),
        "episodes": len(df),
    }


def bootstrap_ci(values: np.ndarray, n: int = 10_000) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    means = RNG.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(KEYS):
        seeds = sorted(g.run_seed.unique())
        if len(seeds) > 1:
            units = [per_unit_metrics(g[g.run_seed == s]) for s in seeds]
        else:  # bootstrap over episodes: one unit per episode
            units = [per_unit_metrics(g.iloc[[i]]) for i in range(len(g))]
        overall = per_unit_metrics(g)
        row = dict(zip(KEYS, key))
        row["n_seeds"] = len(seeds)
        for m in ["collisions_per_100km", "collision_rate_pct", "near_miss_pct", "hard_brakes_per_100km",
                  "lane_changes_per_100km", "mean_speed_mps", "reaction_distance_m", "fallback_pct",
                  "fallback_near_hazard_pct"]:
            vals = np.array([u[m] for u in units], dtype=float)
            lo, hi = bootstrap_ci(vals)
            row[m] = overall[m]
            row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
        row["episodes"] = overall["episodes"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_range(summary: pd.DataFrame, path: str, scenario: str = "far_hazard") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summary[summary.scenario == scenario]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for (pol, tm, te), g in s.groupby(["policy", "train_mode", "test_mode"]):
        g = g.sort_values("range_m")
        if g.range_m.nunique() < 2:
            continue
        lab = f"{pol} (train {tm}, test {te})"
        axes[0].errorbar(g.range_m, g.collision_rate_pct,
                         yerr=[g.collision_rate_pct - g.collision_rate_pct_lo,
                               g.collision_rate_pct_hi - g.collision_rate_pct], marker="o", capsize=3, label=lab)
        axes[1].plot(g.range_m, g.reaction_distance_m, marker="o", label=lab)
    # stopping distance d_stop = v t_r + v^2/(2a) at v = 28 m/s, t_r = 1.5 s
    v, tr = 28.0, 1.5
    for a, ls in ((2.0, "--"), (3.0, "-."), (4.5, ":")):
        axes[1].axhline(v * tr + v * v / (2 * a), color="grey", ls=ls, lw=1, label=f"d_stop (a={a} m/s²)")
    axes[0].set(xlabel="sensing range R [m]", ylabel="collision rate [% episodes]", title=f"{scenario}: safety vs range")
    axes[1].set(xlabel="sensing range R [m]", ylabel="median reaction distance [m]", title="reaction distance vs range")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--out", default="results/summary.csv")
    ap.add_argument("--plot-range", default=None)
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in args.episodes], ignore_index=True)
    summary = summarise(df)
    summary.to_csv(args.out, index=False)
    cols = KEYS + ["n_seeds", "episodes", "collision_rate_pct", "collisions_per_100km", "near_miss_pct",
                   "mean_speed_mps", "reaction_distance_m", "fallback_pct", "fallback_near_hazard_pct"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[cols].round(2).to_string(index=False))
    print(f"wrote {args.out}")
    if args.plot_range:
        plot_range(summary, args.plot_range)


if __name__ == "__main__":
    main()
