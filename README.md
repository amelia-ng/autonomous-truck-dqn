# Deep Reinforcement Learning for Long-Range Autonomous Highway Trucks

- Report Paper: [DRL_Long-Range_Autonomous_Truck_Paper.pdf]("https://github.com/amelia-ng/autonomous-truck-dqn/blob/main/DRL_Long-Range_Autonomous_Truck_Paper.pdf")
- Presentation Slide: [Presentation_Slides.pptx]("https://github.com/amelia-ng/autonomous-truck-dqn/blob/main/Presentation_Slides.pptx")

Project Structure:

```
cis579-project-code/
├── calibration/
│   ├── truckdrive_bins.csv # statistics copied from TruckDrive Tables 4 and 6 as calibration input
│   ├── calibrate.py # Fits the error model. Output: calibration.json, error_model.png
│   ├── calibration.json        
│   └── error_model.png     
├── truckrl/
│   ├── __init__.py  # make_env(): env + perception wrapper
│   ├── vehicles.py  # TruckVehicle (ego), TruckIDMVehicle, TrafficCarIDM
│   ├── env.py  # TruckHighwayEnv: scenarios, hazards, reward, metrics, fast road
│   ├── perception.py # ErrorModel, Tracker, PerceptionWrapper
│   ├── policies.py # RandomPolicy, IDMMobilPolicy (B0), SB3Policy, CautiousPolicy
│   └── ensemble.py # RQ3: ensemble DQN with randomized priors + cautious fallback
├── scripts/
│   ├── train_ensemble.py  # trains ALL RL agents: --k 1 --prior-scale 0 = DQN (RQ1, RQ2); --k 7 = ensemble (RQ3)
│   ├── train_dqn.py  # Trial Only: Plain DQN Stable-Baselines3, not used for any reported result
│   ├── calibrate_threshold.py  # sets the ensemble's fallback threshold on validation seeds
│   ├── rq3_report.py # safety recovered with bootstrap CIs
│   ├── evaluate.py  # a CSV row per test episode
│   ├── aggregate.py  # metrics + bootstrap CIs + range plot
│   └── run_course_experiments.sh # full RQ1/RQ2/RQ3 run matrix
├── tests/  # 14 unit tests (truck physics, error model, wrapper, hazards, ensemble)
├── runs/  # trained agents: dqn_* (single Double DQN, k = 1) and ens_* (ensemble, k = 7)
├── results/  # episodes.csv (one row per test episode), summary.csv, range.png
└── watch.py  # opens a live window of a policy driving (demo / debugging only)
```

### 1. Code Directory for Specific Report Section

| Component | Code | RQ |
|---|---|---|
| Error model | `calibration/calibrate.py` => output: `calibration.json` | RQ1, RQ2, RQ3 |
| Simulator + Perception | `truckrl/env.py`, `truckrl/vehicles.py`, `truckrl/perception.py` | RQ1, RQ2, RQ3|
| Rule-based baseline (B0) and cautious rule | `truckrl/policies.py` (`IDMMobilPolicy`, `CautiousPolicy`) | Baseline, RQ3 |
| DQN agent | `truckrl/ensemble.py`, trained by `scripts/train_ensemble.py --k 1 --prior-scale 0` | RQ1, RQ2 |
| **Ensemble** = 7 Double DQN members with randomized priors + fallback | `truckrl/ensemble.py`, trained by `scripts/train_ensemble.py` (default `--k 7 --prior-scale 3`) | RQ3 |
| Fallback threshold | `scripts/calibrate_threshold.py` | RQ3 |
| Test episodes and statistics | `scripts/evaluate.py`, `scripts/aggregate.py`, `scripts/rq3_report.py` | RQ1, RQ2, RQ3 |


 `scripts/train_dqn.py`: is the project's 1st version of training DQN. This script just trained a plain DQN using Stable-Baseline3. However, SB3 DQN cannot mask invalid action (to stop the truck repeatedly requesting blocked lane changes). Therefore, I use PyTorch to do this and replace the `train_dqn.py` with `scripts/train_ensemble.py` to train from `truckrl/ensemble.py` to create a Double DQN agent.

---

## Step 1: Set up

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
python -m pytest -q  # expect: 14 passed (13 test functions, one parametrized over 2 perception modes)
```

Tested with highway-env 1.12, gymnasium 1.4, stable-baselines3 2.9, Python 3.13.

---

## Step 2: Calibration from TruckDrive (`calibration/`)

**Goal:** turn TruckDrive's published, range-binned results into two functions of distance $d$: the probability $P_\text{det}(d)$ that an object is detected, and the standard deviation $\sigma_x(d)$ of its longitudinal position error.

### 2.1. Statistics imported from TruckDrive

The TruckDrive paper reports perception quality per distance bin. We use the reported summarized statistics because we don't have the  resources and capacity to load the raw dataset and retrieve exact data from it.

| TruckDrive Stats | Description | Bins used | Used for |
|---|---|---|---|
| Table 4 (3D detection) | mAP for Far3D (camera), TransFusion-L (LiDAR), BEVFusion (LiDAR+camera) | 0-50, 50-150, 150-250 m | $P_\text{det}(d)$ |
| Table 6 (depth) | Depth MAE for surround-camera and stereo methods | 0-50, 50-150, 150-250, 250-1000 m | $\sigma_x(d)$ |

The values are in `truckdrive_bins.csv`.

### 2.2. How the numbers become an error model

**Detection:** The paper gives mAP, not recall, so this project uses the *relative* decrease of mAP with distance as a proxy for the drop in detection probability, anchored at an assumed near-range detection probability $p_\text{near}=0.95$:

$$
P_\text{det}(d_b) = p_\text{near} \frac{\text{mAP}(b)}{\text{mAP}(0\text{–}50\,\text{m})}
$$

where $d_b$ is the center of bin $b$ (25, 100, 200 m). Between bin centers we interpolate linearly. Beyond 200 m there is no 3D data, so the curve decays linearly to half its last value at 400 m.

**Position noise:** Depth errors are reported as mean absolute error (MAE). For Gaussian errors $\text{MAE}=\sigma\sqrt{2/\pi}$, so:

$$
\sigma_x(d_b) = \text{MAE}(b)\sqrt{\pi/2}.
$$

The 250-1000 m bin is assigned to $d=325$ m (the middle of the part we use, 250-400 m), and the last segment is extrapolated linearly to 450 m.

**Profiles:** Two calibrated profiles are built:

| Profile | Detection from | Noise from | Description |
|---|---|---|---|
| `calibrated` (main) | BEVFusion (LiDAR+camera) | BridgeDepth (stereo) | Best fused detector, stereo depth error used as a *conservative* proxy for localization error |
| `pessimistic` | Far3D (camera only) | MapAnything (surround camera) | Camera-only perception |

### 2.3. Assumptions

| Parameter | Value | Reason |
|---|---|---|
| $p_\text{near}$ | 0.95 | Paper reports mAP, not recall, we need this to calculate decay |
| Detection tail beyond 200 m | x0.5 at 400 m | No 3D annotations/results beyond 250 m |
| Lateral noise $\sigma_y(d)$ | $0.002\,\text{rad}\cdot d$ (0.4 m at 200 m) | Not reported by paper, we used this to follow standard setting in related papers |
| Velocity noise $\sigma_v(d)$ | $0.3 + 0.005\,d$ m/s | Not reported by paper, we used this to follow standard setting in related papers  |

### 2.4. Run the calibration

```bash
python calibration/calibrate.py
```

Output:

```
calibrated   logistic fit: d50 = 285 m, kappa = 0.008/m, R^2 = 0.56
pessimistic  logistic fit: d50 =  94 m, kappa = 0.135/m, R^2 = 1.00
```

- `calibration.json` holds the interpolation tables used at runtime. 
- `error_model.png` is the report figure (curves + TruckDrive points). 

---

## Step 3: The perception error model (`truckrl/perception.py`)

The `PerceptionWrapper` is a gymnasium `ObservationWrapper`. It sits between highway-env and the agent, and the agent only ever sees its output. Every decision step (0.5 s):

1. **Collect ground truth.** All other vehicles and hazards between 100 m behind and $R$ m ahead of the truck (`--range`, the sensing range of RQ2).
2. **Detect.** Each object at distance $d$ is detected with probability $P_\text{det}(d)$.
3. **Add noise** to detected objects:
   $\tilde{x} = x + \mathcal{N}(0,\sigma_x(d)^2)$, $\tilde{y} = y + \mathcal{N}(0,\sigma_y(d)^2)$,
   $\tilde{v} = v + \mathcal{N}(0,\sigma_v(d)^2)$.
4. **Track.** A simple tracker smooths repeated detections (blend factor 0.6) and keeps missed objects alive for up to 1.5 s, predicting them forward at constant relative velocity.
5. **Assign lanes** from the noisy lateral position. At long range a noisy $y$ can put a car in the wrong lane, which is itself a realistic error.
6. **Encode** a fixed-size vector (327 numbers for 3 lanes): ego speed, target speed, lane one-hot, then for each lane *relative to the truck's lane* (−2 … +2, so the truck's own lane is always the centre block) the 6 nearest tracks ahead and 2 behind, each with 8 features: `[present, dx/100, 20/(20+|dx|), dy/12, dvx/10, dvy/5, sigma_x/50, track_age/1.5]`. The `20/(20+|dx|)` feature makes close objects easy to tell apart; with `dx/400` alone, a car touching the truck (13 m) and one 30 m away differed by only 0.04 and the agent could not learn to keep its distance. Including $\sigma_x$ and track age lets the agent learn how much to trust each object.

**Lane-change shield (on for every agent).** Before an action is executed, `LANE_LEFT`/`LANE_RIGHT` is turned into `IDLE` if a lane change is already in progress, or if the *perceived* target lane is not clear alongside the 21 m truck (±(10.5 + 8) m, more for faster followers). Without it, early agents crashed mostly by side-swiping vehicles during the truck's slow lane changes. That is a near-range problem unrelated to RQ1-RQ3, and learning it cost most of the training budget. The shield uses the same rule as the baseline's MOBIL check, so all agents are treated equally. `info["shielded"]` records when it intervened. Disable it with `make_env(..., lane_change_shield=False)`.

Modes: `perfect` (every object inside $R$), `calibrated`, `pessimistic`. The baseline policy reads `wrapper.last_tracks` (the same noisy object list) instead of the flat vector, so it sees exactly what the RL agents see.

---

## Step 4: Simulation (`truckrl/env.py`, `truckrl/vehicles.py`)

`TruckHighwayEnv` subclasses highway-env's `HighwayEnv`.

**Ego truck (`TruckVehicle`).** 21 m  2.6 m (tractor + 53 ft trailer), acceleration clipped to [−4.5, +0.8] $m/s^2$, top speed 28 m/s. Actions are highway-env's 5 meta-actions: `0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER`. Target speeds are 0, 4, …, 28 m/s, so the truck can stop for a stopped hazard. (highway-env requires evenly spaced target speeds.)

**Traffic.** 50 vehicles (70 in `dense`), 15% trucks (`TruckIDMVehicle`: 16.5 m, slower, larger gaps), the rest cars (`TrafficCarIDM`). All follow IDM + MOBIL. Cars only change lanes if that imposes $\le$  1 m/$s^2$  of braking on their new follower; highway-env's default of 2 m/$s^2$ made cars cut in front of the truck too tightly, because MOBIL assumes the follower can brake like a car.

**Scenarios** (`scenario` in the config):

| Name | Traffic | Hazards | Used for |
|---|---|---|---|
| `cruise` | normal density | none | train + test (All RQs) |
| `dense` | 1.5× density | none | train + test (All RQs) |
| `far_hazard` | normal | 1 stopped object in the ego lane, 250-450 m ahead | train + test (RQ2, RQ3) |
| `double_hazard` | normal | 2 objects in different lanes | test only (out-of-distribution, RQ3) |

Traffic in the hazard lane queues up behind the hazard, and some cars change lanes out of the queue. This makes the far-hazard scenario genuinely hard.

**Reward (CaRL):**

$$
r_t =
\underbrace{\frac{\Delta x_t}{v_{\max}\Delta t}}_{\text{Normalized progress}}
\cdot
0.5^{\mathbb{1}[\mathrm{TTC}_t < 2\,\mathrm{s}]}
\cdot
0.7^{\mathbb{1}[a_t < -3\,\mathrm{m/s}^2]}
\cdot
0.9^{\mathbb{1}[\text{lane change}]},
$$

$$
r_t = -10
\quad \text{and the episode terminates upon collision or leaving the road.}
$$

The −10 terminal penalty (`collision_penalty`) is a deliberate departure from CaRL, which uses termination alone but trains on hundreds of millions of samples. With a course-sized budget (~0.3M steps), termination alone gave too weak a signal and the agent kept crashing. Set `collision_penalty=0` to get the pure CaRL reward.

**Episode:** 120 s at 2 decisions/s (240 steps), physics at 6 Hz (3 sub-steps per decision).

**Metrics in `info` every step:** position, speed, acceleration, TTC to the leader, gap, lane change, hard brake, crash off-road, distance to the hazard, and the **hazard reaction distance**: the true distance to the hazard at the first slowdown or lane change made while the hazard is ahead in the truck's lane *and inside the sensing range*. Reactions to the queue behind the hazard also count

**Speed-ups** (both keep behaviour unchanged):

- `FastStraightRoad` replaces highway-env's pure-Python neighbour search with a vectorised version that is valid on straight roads. It gives identical results in our tests and is 2.3x faster.
- Vehicles more than 150 m behind the truck are removed, since they can no longer interact with it.

Code to test how many decisions ran within 1s (my local machine runs 130 decisions/s): 

```bash
python -c "
import time
from truckrl import make_env
from truckrl.policies import IDMMobilPolicy
env=make_env('cruise','calibrated')
p=IDMMobilPolicy()
o,_=env.reset(seed=0)
t=time.time()

for _ in range(240): o,*_=env.step(p.act(o,env))
print(f'{240/(time.time()-t):.0f} decisions/s')"
```

---

## Step 5: Baseline and training

**Baseline (`IDMMobilPolicy`).** IDM acceleration and MOBIL lane changes computed on the *perceived* tracks, mapped to the same 5 actions:

- Lane change: MOBIL says go, the target lane is clear alongside the truck's 21m body (+8 m margins), and the new follower would not need to brake harder than 2 $m/s^2$.
- Otherwise: SLOWER if IDM acceleration < −0.3, FASTER if > 0.2, else IDLE.

Truck parameters: $v_0=28$, $T=2$ s, $s_0=10$ m, $a_{\max}=0.8$, $b=2$. A highway-env built-in IDMVehicle cannot be used directly as the ego, because it reads the true state, not the wrapper's noisy tracks.

**DQN (RQ1, RQ2): a single masked Double DQN**

```bash
python scripts/train_ensemble.py --k 1 --prior-scale 0 --perception calibrated --range 400 \
    --seed 0 --steps 300000 --n-envs 8
```

- Same trainer as the RQ3 ensemble (Step 7), with one member and no prior.
- Training samples a scenario at every reset (cruise 40%, dense 20%, far_hazard 40%); `double_hazard` is never used in training.
- Network: MLP 327-256-256-5. Double-DQN target (online network selects the next action among the *allowed* ones, target network evaluates it), Huber loss.
- Action mask: lane changes that the shield would block are masked out when choosing actions and in the Double-DQN target.
- Settings: learning rate 5e-4, buffer 200k, batch 64, γ = 0.99, target update every 1000 steps, learning starts after 5000 steps, gradient clipping 10, ε decays from 0.5 to 0.02 over the first 20% of steps.
- The replay buffer's bootstrap mask (`mask_prob` 0.5) is still applied with K = 1, so each update learns from about half of the 64 sampled transitions.
- RQ1 trains with `--perception perfect` and `--perception calibrated` at `--range 400`; RQ2 trains with `--perception calibrated` at `--range 100 / 150 / 250` (R = 400 is reused from RQ1).
- Output: `runs/dqn_<perception>_R<range>_feat_ns<noise>_s<seed>/` containing `ensemble.pt` (weights), `ensemble_config.json`, `config.json` (command-line arguments) and `progress.csv`.

At 8 parallel environments a 300k-step run takes about 13-17 minutes. `progress.csv` (written every 5000 steps: mean return and crash rate over the last 50 episodes, $\epsilon$, loss, steps/s) is the learning curve; check it before scaling up.

---

## Step 6:  Evaluation (`scripts/evaluate.py`, `scripts/aggregate.py`)

**Protocol.**

- Test episodes use seeds 100000, 100001, …, which never occur in training.
- Every policy is tested on the same seeds, so comparisons are paired.
- 200 episodes per (policy, test mode, range, scenario).
- 3 training seeds per learned configuration.

```bash
# baseline, every perception mode and range
python scripts/evaluate.py --policy idm --name idm_mobil \
    --perception perfect calibrated pessimistic --range 100 150 250 400 \
    --scenarios cruise dense far_hazard --episodes 200 --workers 8 --out results/episodes.csv

# a trained DQN
python scripts/evaluate.py --policy qnet:runs/dqn_perfect_R400_feat_ns1.0_s0 --name dqn \
    --train-mode perfect --run-seed 0 --perception perfect calibrated pessimistic --range 400 \
    --scenarios cruise dense far_hazard --episodes 200 --workers 8 --out results/episodes.csv

python scripts/aggregate.py results/episodes.csv --out results/summary.csv --plot-range results/range.png
```

**`--policy` options:** `idm` (IDM+MOBIL baseline), `random`, `qnet:<run dir>` (single Double DQN, no fallback), `ens:<run dir>` (ensemble with fallback), `ensnofb:<run dir>` (ensemble mean, fallback off), `cautious:<run dir>` (cautious rule around a trained Q-network). `sb3:<model.zip>` only loads legacy Stable-Baselines3 models and was not used for the reported results.

Or run everything at once: `bash scripts/run_course_experiments.sh` (set `STEPS`, `SEEDS`,
`EPISODES`, `WORKERS` as environment variables).

**Per-episode CSV columns:** policy, train_mode, run_seed, test_mode, range_m, noise_scale, scenario, episode_seed, steps, return, distance_km, collided, offroad, min_ttc_s, near_miss (min TTC < 1.5 s), hard_brakes, lane_changes, mean_speed_mps, reaction_distance_m, hazard_scenario, fallback_steps, near_hazard_steps, fallback_near_hazard_steps (the last three are used by RQ3).

**Summary metrics** (per group; 95% bootstrap CI over training seeds, or over episodes for the baseline):

| Metric | Definition |
|---|---|
| `collision_rate_pct` | % of episodes ending in a collision or off-road (main far-hazard safety metric) |
| `collisions_per_100km` | collisions/ km driven x 100 |
| `near_miss_pct` | % of episodes with min TTC < 1.5 s |
| `reaction_distance_m` | median hazard reaction distance (RQ2), compare with $d_\text{stop}$ |
| `mean_speed_mps`, `hard_brakes_per_100km`, `lane_changes_per_100km` | efficiency and comfort |

`range.png` plots collision rate and reaction distance against $R$, with stopping-distance lines
$d_\text{stop}=v t_r + v^2/(2a)$ for $v=28$ m/s, $t_r=1.5$ s and $a$ = 2, 3, 4.5 m/s².

### Validation results

From our test runs with 16 seeds per row:

| Check | Result | Expected |
|---|---|---|
| Unit tests | 14/14 pass | all pass |
| B0, perfect, `cruise` | 0/16 collisions | $\approx 0$ |
| B0, calibrated, `cruise` | 0/16 collisions | $\approx 0$ |
| Policy that never brakes, `far_hazard` | 16/16 collisions |$\approx 100%$ |
| B0, perfect / calibrated / pessimistic, `far_hazard` | 3 / 4 / 3 of 16 collisions | > 0 |

Baseline's far-hazard crashes come mostly from cars cutting in as they leave the queue. Its reaction is driven by the nearest leader, not by long-range sensing, so its collision rate barely changes with perception quality. The RL agent can learn to use the long range; that contrast is the point of RQ1/RQ2. With 16 episodes the confidence intervals are about ±20 points, which is why the protocol uses 200 episodes $\times$  3 seeds.

---

## Limitations of the simulation

- The perception error model is statistical and per-object independent.
- There is no occlusion, no correlated misses (weather, glare), and no false positives.
- Detection uses mAP ratios as a proxy for recall; noise uses camera depth error as a proxy for localization error; beyond 200–325 m the curves are extrapolated (see Step 2.3).
- The truck is a single rigid body (no trailer articulation); highway-env's lateral dynamics with a 21 m wheelbase make lane changes slow, which is roughly realistic but not validated.
- Traffic is IDM + MOBIL, queue behaviour behind a stopped hazard (including some reversing of stopped cars by highway-env's recovery logic) is simplified.
- All results are simulation-only.

## Step 7: The uncertainty-aware agent for RQ3 (`truckrl/ensemble.py`)

### 7.1 Model

K = 7 Q-networks (MLP 256-256 each). Member $k$ is a trainable network plus a **fixed random prior** network that is never trained (Osband et al., 2018), scaled by $\beta = 3$:

$$
Q_k(s,a) = f_{\theta_k}(s,a) + \beta\, p_k(s,a), \qquad k = 1,\dots,K
$$

**Bootstrapping.** Every transition in the replay buffer carries a random 0/1 mask per member (probability 0.5), and member $k$ only learns from transitions where its mask is 1. Members therefore see different data. Where data are plentiful they all learn to agree; where data are scarce, their different priors keep them apart.

**Loss.** Each member uses a Double-DQN target: the online member picks the next action, its target copy evaluates it. The loss is Huber, weighted by the mask:

$$
y_k = r + \gamma (1-d)\, Q^{-}_k\!\left(s', \arg\max_{a'} Q_k(s',a')\right), \qquad
\mathcal{L} = \sum_k \frac{\sum_i m_{ik}\, \text{Huber}\big(Q_k(s_i,a_i) - y_{ik}\big)}{\sum_i m_{ik}}
$$

where $d=1$ only for real terminations (crash, off-road). Time-limit truncation bootstraps.

**Exploration during training** (bootstrapped DQN). Each parallel environment follows one randomly
chosen member greedily for a whole episode, which gives consistent, "deep" exploration. On top of
that, ε decays from 0.5 to 0.02 over the first 20% of training.

**Acting at test time, with the cautious fallback** (Hoel et al., 2020):

$$
a^* = \arg\max_a \bar Q(s,a), \qquad
c_v = \frac{\operatorname{std}_k Q_k(s,a^*)}{|\bar Q(s,a^*)|}, \qquad
c_v > c_v^\text{safe} \;\Rightarrow\; \texttt{SLOWER}\ (\text{stay in lane})
$$

### 7.2 Choosing the threshold for validation

`calibrate_threshold.py` drives the agent *without* fallback on validation seeds (50000+, the training scenario mix and training perception mode). It records $c_v$ at every step and sets $c_v^\text{safe}$ to the 95th percentile. The agent then falls back in roughly the 5% most uncertain situations it meets in normal driving. The threshold is saved in `threshold.json` next to the model and loaded automatically.

### 7.3 Comparisons and ablations

| Name in results | What it is | Question it answers |
|---|---|---|
| `dqn` (train perfect) | Perfect-trained DQN tested with calibrated perception. Trained with `train_ensemble.py --k 1 --prior-scale 0`, i.e. the same code without the ensemble (a plain Double DQN with the action mask), evaluated with `qnet:<dir>` | The RQ1 gap to recover |
| `dqn` (train calibrated) | DQN trained with the error model | Does training with noise already fix it? |
| `ensemble` | Ensemble + fallback + uncertainty features | The proposed agent |
| `ensemble_nofb` | Same model, fallback off (acts on the ensemble mean) | Is it the fallback or the ensemble itself? |
| `ensemble_nofeat` | Ensemble trained and tested without $\sigma_x$ / track-age features | Do the per-object uncertainty features matter? |
| `cautious_dqn` | Calibrated DQN + rule: SLOWER if the lead object is uncertain (missed this step or $\sigma_x > 0.2\,d$) and closer than the comfortable stopping distance | Does the ensemble beat a cheap heuristic? |
| `idm_mobil` | Rule-based B0 | Non-learning reference |

Scenarios for RQ3: `cruise` (no hazard: fallback should rarely fire), `far_hazard`, and
`double_hazard` (two blocked lanes; never seen in training, so it tests out-of-distribution
behaviour). Test with `calibrated` and `pessimistic` perception.

### 7.4. Commands

```bash
# train (3 seeds each) — main agent and the no-uncertainty-features ablation
python scripts/train_ensemble.py --perception calibrated --range 400 --seed 0 --steps 300000 --n-envs 8
python scripts/train_ensemble.py --perception calibrated --range 400 --seed 0 --steps 300000 --n-envs 8 \
    --no-uncertainty-features

# set the fallback threshold on validation seeds
python scripts/calibrate_threshold.py runs/ens_calibrated_R400_feat_ns1.0_s0 --episodes 40

# evaluate (ens: = with fallback, ensnofb: = without, cautious: = heuristic around a DQN)
python scripts/evaluate.py --policy ens:runs/ens_calibrated_R400_feat_ns1.0_s0 --name ensemble \
    --train-mode calibrated --run-seed 0 --perception calibrated pessimistic \
    --scenarios cruise far_hazard double_hazard --episodes 200 --out results/episodes.csv

# RQ3 table: safety recovered (with bootstrap CI) and speed cost for every method
python scripts/rq3_report.py results/episodes.csv --scenario far_hazard --range 400 --test-mode calibrated
```

- `train_ensemble.py` writes `progress.csv` (steps, mean return and crash rate over the last 50 episodes, $\epsilon$, loss, steps/s) every 5000 steps, then plot it as the learning curve. 
- Evaluation adds three columns used only by RQ3: `fallback_steps`, `near_hazard_steps` (steps with the hazard ahead in the truck's lane and inside the sensing range) and `fallback_near_hazard_steps`. `aggregate.py` turns them into `fallback_pct` and `fallback_near_hazard_pct`.
- **Cost.** Each training step evaluates 7 small networks, which is negligible next to the simulator. Ensemble training runs at about the same steps/s as DQN.


## Step 8: Summary of commands to run the repo

```bash
# 1. Setup
cd ~/cis579-project-code
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
python -m pytest -q

# 2. Calibration
python calibration/calibrate.py

# 3. [Optional] Measure simulator speed

python -c "
import time
from truckrl import make_env
from truckrl.policies import IDMMobilPolicy
env=make_env('cruise','calibrated')
p=IDMMobilPolicy()
o,_=env.reset(seed=0)
t=time.time()
for _ in range(240): 
  o,*_=env.step(p.act(o,env))
print(f'{240/(time.time()-t):.0f} decisions/s')"

# 4. Full pipeline: 21 training runs (15 single-DQN + 6 ensemble), thresholds, evaluation and reports (about 8h on my local Macbook)
mv results results_old   # the evaluation APPENDS to episodes.csv, so start clean if the project has already been run before
caffeinate -i env STEPS=300000 SEEDS="0 1 2" EPISODES=200 WORKERS=8 NENVS=8 \
  bash scripts/run_course_experiments.sh


# 5. Look at results
python scripts/aggregate.py results/episodes.csv --out results/summary.csv --plot-range results/range.png
python scripts/rq3_report.py results/episodes.csv --scenario far_hazard --range 400 --test-mode calibrated
python watch.py --policy ens:runs/ens_calibrated_R400_feat_ns1.0_s0 --scenario far_hazard
```

