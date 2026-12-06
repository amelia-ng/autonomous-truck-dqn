
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truckrl import make_env  # noqa: E402
from truckrl.ensemble import EnsemblePolicy  # noqa: E402

VAL_SEED_BASE = 50_000
VAL_SCENARIOS = ("cruise", "dense", "far_hazard")


def run(job):
    model_dir, scen, seed, mode, R, ns, unc = job
    env = make_env(scen, mode, R, ns, uncertainty_features=unc)
    pol = EnsemblePolicy(model_dir, fallback=False)
    obs, _ = env.reset(seed=seed)
    cvs, done = [], False
    while not done:
        a = pol.act(obs, env)
        cvs.append(pol.last_cv)
        obs, _, te, tr, _ = env.step(a)
        done = te or tr
    return cvs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--episodes", type=int, default=40, help="per scenario")
    ap.add_argument("--percentile", type=float, default=95.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = json.loads((Path(args.model_dir) / "config.json").read_text())
    unc = not cfg.get("no_uncertainty_features", False)
    jobs = [(args.model_dir, s, VAL_SEED_BASE + i, cfg["perception"], cfg["range"], cfg["noise_scale"], unc)
            for s in VAL_SCENARIOS for i in range(args.episodes)]
    with Pool(args.workers) as pool:
        cvs = np.concatenate([np.array(c) for c in pool.map(run, jobs)])
    thr = float(np.percentile(cvs, args.percentile))
    result = {"threshold": thr, "percentile": args.percentile, "n_steps": int(cvs.size),
              "cv_median": float(np.median(cvs)), "cv_p99": float(np.percentile(cvs, 99)),
              "validation_seeds": f"{VAL_SEED_BASE}..{VAL_SEED_BASE + args.episodes - 1}",
              "scenarios": list(VAL_SCENARIOS)}
    (Path(args.model_dir) / "threshold.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
