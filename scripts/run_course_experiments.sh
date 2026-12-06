set -euo pipefail
cd "$(dirname "$0")/.."

STEPS=${STEPS:-300000}
SEEDS=${SEEDS:-"0 1 2"}
EPISODES=${EPISODES:-200}
WORKERS=${WORKERS:-8}
NENVS=${NENVS:-8}
OUT=results/episodes.csv

# Training
for s in $SEEDS; do
  # DQN = same code as the ensemble with K=1 and no prior (masked Double DQN) -> runs/dqn_<mode>_R<R>_feat_ns1.0_s<seed>
  DQN="python scripts/train_ensemble.py --k 1 --prior-scale 0 --seed $s --steps $STEPS --n-envs $NENVS"
  # RQ1: perfect-trained (oracle) vs calibrated-trained, R = 400 m
  $DQN --perception perfect --range 400
  $DQN --perception calibrated --range 400
  # RQ2: calibrated perception, shorter sensing ranges (R = 400 reused from above)
  for R in 100 150 250; do
    $DQN --perception calibrated --range "$R"
  done
done

# Evaluation
SCEN="cruise dense far_hazard"
# Baseline B0 (no training): every perception mode, every range
python scripts/evaluate.py --policy idm --name idm_mobil --perception perfect calibrated pessimistic \
  --range 100 150 250 400 --scenarios $SCEN --episodes "$EPISODES" --workers "$WORKERS" --out $OUT

for s in $SEEDS; do
  # RQ1: train-mode x test-mode grid at R = 400 m
  for TM in perfect calibrated; do
    python scripts/evaluate.py --policy "qnet:runs/dqn_${TM}_R400_feat_ns1.0_s${s}" --name dqn \
      --train-mode "$TM" --run-seed "$s" --perception perfect calibrated pessimistic --range 400 \
      --scenarios $SCEN --episodes "$EPISODES" --workers "$WORKERS" --out $OUT
  done
  # RQ2: each range-specific agent tested at its own range
  for R in 100 150 250; do
    python scripts/evaluate.py --policy "qnet:runs/dqn_calibrated_R${R}_feat_ns1.0_s${s}" --name dqn \
      --train-mode calibrated --run-seed "$s" --perception calibrated --range "$R" \
      --scenarios far_hazard cruise --episodes "$EPISODES" --workers "$WORKERS" --out $OUT
  done
done

# RQ3: Uncertainty-aware ensemble (calibrated perception, R = 400 m) vs DQN and IDM baselines
for s in $SEEDS; do
  python scripts/train_ensemble.py --perception calibrated --range 400 --seed "$s" --steps "$STEPS" --n-envs "$NENVS"
  python scripts/train_ensemble.py --perception calibrated --range 400 --seed "$s" --steps "$STEPS" --n-envs "$NENVS" \
    --no-uncertainty-features
  for D in runs/ens_calibrated_R400_feat_ns1.0_s${s} runs/ens_calibrated_R400_nofeat_ns1.0_s${s}; do
    python scripts/calibrate_threshold.py "$D" --episodes 40 --workers "$WORKERS"
  done
done

RQ3_SCEN="cruise far_hazard double_hazard"
for s in $SEEDS; do
  ENS=runs/ens_calibrated_R400_feat_ns1.0_s${s}
  NOFEAT=runs/ens_calibrated_R400_nofeat_ns1.0_s${s}
  common="--run-seed $s --perception calibrated pessimistic --range 400 --scenarios $RQ3_SCEN --episodes $EPISODES --workers $WORKERS --out $OUT"
  python scripts/evaluate.py --policy "ens:$ENS"     --name ensemble        --train-mode calibrated $common
  python scripts/evaluate.py --policy "ensnofb:$ENS" --name ensemble_nofb   --train-mode calibrated $common
  python scripts/evaluate.py --policy "ens:$NOFEAT"  --name ensemble_nofeat --train-mode calibrated $common
  python scripts/evaluate.py --policy "cautious:runs/dqn_calibrated_R400_feat_ns1.0_s${s}" --name cautious_dqn \
    --train-mode calibrated $common
  # DQN baselines on the out-of-distribution scenario (RQ1 runs above did not include it)
  for TM in perfect calibrated; do
    python scripts/evaluate.py --policy "qnet:runs/dqn_${TM}_R400_feat_ns1.0_s${s}" --name dqn --train-mode "$TM" \
      --run-seed "$s" --perception perfect calibrated pessimistic --range 400 --scenarios double_hazard \
      --episodes "$EPISODES" --workers "$WORKERS" --out $OUT
  done
done
python scripts/evaluate.py --policy idm --name idm_mobil --perception perfect calibrated pessimistic --range 400 \
  --scenarios double_hazard --episodes "$EPISODES" --workers "$WORKERS" --out $OUT

python scripts/aggregate.py $OUT --out results/summary.csv --plot-range results/range.png
for SC in far_hazard double_hazard; do
  python scripts/rq3_report.py $OUT --scenario $SC --range 400 --test-mode calibrated
done
