# arm-push: scripted expert, imitation or trial and error?

A simulated **Franka Emika Panda** (7 DoF, MuJoCo) has to push a box to a goal on a table. I compare four ways
of getting that behaviour, **on the same 500 held-out test configurations**, plus a second test set with a shifted
configuration distribution that no policy was trained on:

| | How the policy is obtained | Sees the expert? | Reward |
|---|---|---|---|
| **Scripted expert** | hand-written geometric controller (orbit the box, push along the line of centres) | n/a | n/a |
| **Behaviour cloning (+ DAgger)** | PyTorch network trained to imitate the expert (supervised) | yes | none |
| **PPO** | same network, trained by reinforcement learning on a dense shaped reward | never | dense |
| **SAC + HER** | same network as actor, off-policy RL with hindsight relabelling | never | sparse (0 / −1) |

![All policies on the same out-of-distribution test configuration](results/comparison_ood.gif)

*Same OOD test configuration (heavier, grippier box, long push) for every policy. Here DAgger times out while
the others succeed. MP4: [`results/videos/comparison_ood.mp4`](results/videos/comparison_ood.mp4),
in-distribution version: [`results/comparison.gif`](results/comparison.gif).*

## Results

500 test configurations never seen during training or model selection, identical for every policy
(`python -m eval.benchmark`). **ID** = same distribution as training. **OOD** = box about 2.5× heavier
(0.4–0.6 kg vs 0.1–0.3 kg), higher friction (μ 0.6–0.8 vs 0.3–0.5) and longer pushes (22–30 cm vs 10–22 cm).

| Policy | Success, ID | 95 % CI | Success, OOD | 95 % CI | Time to success, ID (s) | Push efficiency, ID |
|---|---:|---:|---:|---:|---:|---:|
| Scripted expert | **100.0 %** | 99–100 % | **100.0 %** | 99–100 % | 1.77 | 0.91 |
| BC (1000 demos) | 97.8 % | 96–99 % | 65.8 % | 62–70 % | 2.04 | 0.85 |
| DAgger | **100.0 %** | 99–100 % | 81.4 % | 78–85 % | 1.87 | 0.88 |
| PPO | **99.6 %** | 99–100 % | **97.6 %** | 96–99 % | 1.83 | 0.84 |
| SAC + HER | 99.2 % | 98–100 % | 76.4 % | 72–80 % | **1.43** | 0.84 |
| Random | 0.0 % | 0–1 % | 0.0 % | 0–1 % | n/a | n/a |

Success = box centre within 3 cm of the goal before the 6 s limit. 95 % CIs are Wilson intervals. *Push efficiency* =
straight-line distance the box had to travel / length of the box's actual path (1 = perfectly straight push),
averaged over successful episodes. No policy ever pushed the box off the table; every failure above is a timeout.
Full table (final distance with bootstrap CI, path lengths, action smoothness): [`results/benchmark.md`](results/benchmark.md),
per-episode records: [`results/benchmark_episodes.json`](results/benchmark_episodes.json).

![Success on the test sets](results/benchmark.png)

**Which part of the shift hurts?** Same 500 seeds, one factor shifted at a time:

| Policy | ID | Heavier + grippier box only | Longer pushes only | Both (OOD) |
|---|---:|---:|---:|---:|
| Scripted expert | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| BC | 97.8 % | 88.2 % | 85.0 % | 65.8 % |
| DAgger | 100.0 % | 94.0 % | 92.2 % | 81.4 % |
| PPO | 99.6 % | 99.8 % | 98.2 % | 97.6 % |
| SAC + HER | 99.2 % | 99.4 % | 79.0 % | 76.4 % |

**Observation noise** (Gaussian noise on the measured pusher and box positions, 200 ID test seeds):

| Policy | σ = 0 | σ = 5 mm | σ = 10 mm | σ = 20 mm |
|---|---:|---:|---:|---:|
| Scripted expert | 100.0 % | 100.0 % | 98.5 % | **2.0 %** |
| BC | 97.8 % | 96.5 % | 96.5 % | 71.5 % |
| DAgger | 100.0 % | 100.0 % | 100.0 % | **93.0 %** |
| PPO | 99.6 % | 99.0 % | 99.0 % | 89.0 % |
| SAC + HER | 99.2 % | 99.5 % | 100.0 % | 87.0 % |

**What I take away from this**

1. **In distribution, the test set barely separates the methods.** Expert, DAgger, PPO and SAC + HER are all within
   their confidence intervals of 100 %, and BC is close behind (97.8 %). The interesting differences only show up
   under shift. SAC + HER is the fastest policy (1.43 s to success vs 1.77 s for the expert).
2. **Under shift the methods fail differently.** On the OOD set BC drops to 65.8 %, DAgger to 81.4 % and SAC + HER to
   76.4 %, while PPO stays at 97.6 %. The decomposition shows *what* breaks:
   - BC and DAgger lose points on **both** factors, and the two compound. DAgger helps a lot (+15.6 points OOD)
     because it trains on the states the learner actually visits, but those rollouts still come from the training
     distribution only.
   - SAC + HER is **unaffected by the heavier box** (99.4 %) but fails on **longer pushes** (79.0 %). HER only relabels
     goals the box actually reached during training, so goals 22–30 cm away are outside everything the critic has
     seen. Its short horizon (γ = 0.95, vs 0.99 for PPO) may add to this. Both explanations are hypotheses that I
     have not tested.
   - PPO is robust to both. My guess is that its own exploration covers more of the state space (slow box, pusher
     lagging, misaligned contact) than near-perfect expert demonstrations do. This is not tested either.

   This is one shift that I chose. It does not show that one family of methods generalises better in general.
3. **The expert is perfect but brittle.** It switches between "go around" and "push" with hard geometric
   thresholds. With 20 mm position noise the switch flickers and it collapses to 2 %, while every learned policy
   degrades gracefully (DAgger 93 %, PPO 89 %, SAC + HER 87 %, BC 71.5 %). Even the networks trained only on the
   expert's labels smooth its decision boundaries.
4. **Data cost.** BC needs ~1000 demonstrations (44 k state-action pairs) to reach 97.8 %. With 100 it reaches 42.8 %
   (see ablations). Without any demonstration, PPO needs ~0.8 M environment steps to reach 100 % validation success
   (about 10 min of wall time) and SAC + HER ~0.9 M (about 90 min, partly while sharing the CPU with other runs:
   off-policy updates and HER sampling cost much more per step on a CPU).
5. **Reward shaping matters for PPO.** Without the pusher-to-box shaping term PPO reaches only 85.6 % ID / 63.6 % OOD
   after the same 2 M steps.

### PPO learning by trial and error

The same test configuration replayed with PPO snapshots from 0 to 2 M steps (`python -m eval.video --evolution`):
first random motion, then reaching the box, then pushing it to the goal.

![PPO during training](results/ppo_evolution.gif)

MP4: [`results/videos/ppo_evolution.mp4`](results/videos/ppo_evolution.mp4).

![RL learning curves](results/rl_learning_curves.png)

---

## Contents

1. [Results](#results)
2. [The environment](#the-environment)
3. [The scripted expert](#the-scripted-expert)
4. [The shared network](#the-shared-network)
5. [Behaviour cloning and DAgger](#behaviour-cloning-and-dagger)
6. [PPO](#ppo)
7. [SAC + HER](#sac--her)
8. [Ablations](#ablations)
9. [Evaluation protocol](#evaluation-protocol)
10. [Reproduce](#reproduce)
11. [Repository layout](#repository-layout)
12. [Limitations and next steps](#limitations-and-next-steps)

---

## The environment

`env/`: [Gymnasium](https://gymnasium.farama.org/) API, [MuJoCo](https://mujoco.org/) physics.

- **Robot**: Franka Emika Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (Apache-2.0) with a 12 cm rod as end effector instead of the gripper, joint position actuators as in Menagerie,
  gravity compensation on. Only the collision meshes are kept (128 kB instead of 31 MB), see `assets/panda/`.
- **Action**: normalised 2-D velocity of the rod tip in the table plane, `a ∈ [-1, 1]²` → up to 0.3 m/s per axis,
  25 Hz. The tip height and a vertical rod are held fixed.
- **Low-level control** (`env/kinematics.py`): damped-least-squares differential IK (position + rod
  orientation, posture task in the null space) on a *kinematic copy* of the model. The resulting joint targets are
  tracked by the simulated actuators through the full rigid-body dynamics and contacts (physics at 500 Hz). The
  commanded target is kept on a 3 cm leash around the measured tip, so a blocked pusher cannot wind up a large error.
- **Task**: a 5 cm cube with random position, yaw, mass (0.1–0.3 kg) and friction (μ 0.3–0.5). Goal 10–22 cm away
  in a random direction. Pusher start 0.30–0.38 m in front of the robot. Because the pusher stays at box height, the
  policy often has to **go around the box** before it can push.
- **Observation**: dict in the style of Gymnasium-Robotics `FetchPush` (`observation`, `achieved_goal`,
  `desired_goal`, vectorised `compute_reward`), so HER works directly. Contents: tip position and velocity, box
  position, box yaw as `(sin 4θ, cos 4θ)` (a cube is 90° symmetric), box velocity, box − tip. Every learned policy
  sees the same flat 16-D vector (`env/wrappers.py`: the above + goal + goal − box, with fixed scaling and no running
  statistics).
- **Episode end**: success (box within 3 cm of the goal), failure (box leaves the table area or tips over) or 6 s.
- **Disjoint seeds** (`env/seeds.py`): demonstrations, DAgger rollouts, RL workers, validation and test never share
  a configuration.

A detail that cost me time: changing the box mass at reset without calling `mj_setConst` (MuJoCo caches
mass-dependent constraint scaling) made contacts explode with heavy boxes. There is a regression test for it.

## The scripted expert

`expert/scripted.py`. It is the **reference** and the **source of demonstrations**. It reads only what the learned
policies get (tip, box, goal), no privileged simulator state, and it is **stateless** (the action is a function of
the current observation only), so DAgger can query it in any state.

1. Push direction `u = (goal − box) / |goal − box|`; pre-push point 5.5 cm behind the box.
2. **Orbit**: if the tip is not within ±26° of the pre-push direction, move tangentially around the box on a 7.5 cm
   circle (box corner + rod radius = 5 cm) in the shorter direction, with a radial P-term.
3. **Approach**, then **push** along `u` with a lateral correction that keeps tip, box and goal aligned (an
   off-centre push makes the box drift and rotate). Slow down near the goal so the box does not overshoot.

My first version went to a waypoint beside the box when the straight path to the pre-push point was blocked. It
got stuck when that waypoint sat on the blocked segment itself (93 % on the first 100 test seeds). Orbiting fixed
it: 100 % on 500 ID and 500 OOD test configurations.

## The shared network

`models/networks.py`: **one architecture for every learner**: MLP 16 → 256 → 256 → 2 (ReLU), 70.7 k parameters.
BC, DAgger, the PPO actor and the SAC actor have exactly this layout, so differences come from the algorithm and its
data, not from capacity. PPO and SAC actors are exported to the same checkpoint format (`rl/export.py`, exact
equivalence with SB3's deterministic action checked by `tests/test_rl.py`), and evaluation never needs SB3.

| Choice | Why |
|---|---|
| Hand-crafted relative features (box − tip, goal − box) | The task is about relative geometry. Giving the differences directly saves the network from learning subtractions. |
| Fixed input scaling instead of running normalisation | Every algorithm sees identical inputs; no normaliser state to save or synchronise. |
| Linear head + clip for regression (BC/DAgger/PPO) | The expert often saturates at ±1. With `tanh` that requires infinite pre-activations and the gradient vanishes. |
| `tanh` head for SAC | Required by SAC's squashed Gaussian. Recorded in the checkpoint (`squash`). |

## Behaviour cloning and DAgger

`bc/`: 1000 expert episodes (44 411 state-action pairs, no failed demos to discard), MSE regression, Adam + cosine
schedule, 60 epochs. The train/validation split is **by episode** (consecutive steps are near-duplicates, mixing
them would inflate validation). Best validation MSE 0.028. Training takes about 30 s on CPU.

![BC loss](results/bc_loss.png)

BC only sees states the expert visits. When the learner drifts, it reaches states the expert never showed
(*covariate shift*). **DAgger** (Ross et al., 2011) rolls out the learner, labels every visited state with the
expert's action, aggregates and retrains: 8 iterations × 200 rollouts, 124 k pairs at the end. The checkpoint is
chosen on 200 validation seeds (success, then final distance): iteration 5.

![DAgger](results/dagger.png)

## PPO

`rl/train_ppo.py`: [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) PPO, 8 parallel environments,
2 M steps (26 min on a 4-vCPU machine, no GPU). PPO never sees the expert.

**Reward** (`env/config.py::RewardConfig`):

| Term | Value | Role |
|---|---|---|
| Progress | +10 per metre the box gets closer to the goal | potential-based shaping (Ng et al., 1999): dense signal, optimal policy unchanged |
| Reach | +2 per metre the pusher gets closer to the box | potential-based shaping; finds the box before it ever moves it (ablated below) |
| Success | +5 | terminal |
| Failure | −5 | box off the table or tipped |
| Time | −0.01 per step | prefers fast solutions |

Hyperparameters: 512 steps × 8 envs per update, 10 epochs, batch 512, lr 3·10⁻⁴, γ = 0.99, λ = 0.95, clip 0.2,
`log_std_init = −0.5`, separate 256-256 actor and critic. Every 100 k steps the actor is exported and evaluated on 100
validation seeds. The best one is kept (selection on validation, numbers above on the separate test set).
Snapshots at log-spaced steps (0, 25 k, 50 k, 100 k, …, 1.6 M, end) feed the evolution video.

## SAC + HER

`rl/train_sac_her.py`: SAC with SB3's `HerReplayBuffer` (`future` strategy, 4 relabelled goals per transition) on the
**sparse** reward (0 within 3 cm of the goal, −1 otherwise), γ = 0.95, batch 512, lr 10⁻³, one gradient step per 4
transitions, 8 environments. The actor uses the same 256-256 MLP on the same 16-D features (a weight-free
features extractor, `rl/features.py`, mirrors the flat wrapper exactly).

1 M steps took 101 min on the 4-vCPU machine (part of it while sharing the CPU with other runs), about
150–200 steps/s vs about 1 300 for PPO. Validation success stays near 0 % for the first 300 k steps, then climbs to
83 % at 550 k and 100 % at 900 k (curve above). The best validation checkpoint (900 k) is the one benchmarked.
An earlier 300 k-step run (4 environments) was too short: it had only reached 18 % when it stopped, so I discarded it
and re-ran with 1 M steps.

With the sparse reward and no shaping, SAC + HER learns the fastest policy of all (1.43 s to success on the ID test
set) but the least robust to longer pushes (see Results).

## Ablations

All on the same 500 ID + 500 OOD test seeds (`python -m eval.ablations`).

**BC: number of demonstrations** (same network, same training recipe, first *n* of the 1000 demonstrations):

| Demonstrations | Pairs | Success, ID | 95 % CI | Success, OOD | 95 % CI |
|---:|---:|---:|---:|---:|---:|
| 25 | 1.1 k | 11.6 % | 9–15 % | 5.0 % | 3–7 % |
| 50 | 2.2 k | 23.6 % | 20–28 % | 13.2 % | 11–16 % |
| 100 | 4.4 k | 42.8 % | 39–47 % | 22.0 % | 19–26 % |
| 250 | 11.2 k | 63.6 % | 59–68 % | 40.4 % | 36–45 % |
| 500 | 22.2 k | 86.0 % | 83–89 % | 51.4 % | 47–56 % |
| 1000 | 44.4 k | 97.8 % | 96–99 % | 65.8 % | 62–70 % |

![BC data efficiency](results/bc_data_size.png)

**PPO: reward shaping** (2 M steps each, same hyperparameters and seed):

| Reward | Success, ID | 95 % CI | Success, OOD | 95 % CI | Time to success, ID |
|---|---:|---:|---:|---:|---:|
| Progress + reach shaping (default) | 99.6 % | 99–100 % | 97.6 % | 96–99 % | 1.83 s |
| Progress only (`--no-reach`) | 85.6 % | 82–88 % | 63.6 % | 59–68 % | 3.06 s |

**SAC: HER vs no HER** (sparse reward, 1 M steps each, same hyperparameters and seed):

| Replay | Success, ID | 95 % CI | Success, OOD | 95 % CI | Best validation success |
|---|---:|---:|---:|---:|---:|
| HER (`future`, 4 goals) | 99.2 % | 98–100 % | 76.4 % | 72–80 % | 100 % (at 900 k) |
| Plain replay (`--no-her`) | 9.4 % | 7–12 % | 2.0 % | 1–4 % | 13 % (at 1 M) |

With a sparse reward, almost no random episode reaches the goal, so plain SAC gets nearly no learning signal.
Relabelling with goals the box did reach turns every episode into useful data.

**Observation noise** and the **OOD decomposition** are in the [Results](#results) section.

## Evaluation protocol

- **Splits**: demonstration seeds `0…`, DAgger `100 000…`, validation `200 000…`, RL workers `300 000…`, test
  `1 000 000…` (`env/seeds.py`, disjointness checked by a test). The OOD set reuses the test seeds with the shifted
  sampler (`env.config.ood_config`).
- **Model selection** only on validation seeds. **Test** seeds are used once, for the final tables.
- **Uncertainty**: Wilson 95 % intervals for success rates, bootstrap 95 % intervals for continuous metrics
  (`eval/metrics.py`).
- **Same configurations for every policy**: a seed fully determines the box pose, mass, friction, goal and start.
- **Caveat**: one training seed per method. The confidence intervals cover evaluation noise (which test
  configurations were drawn), not training noise (TODO: 3 seeds for PPO and DAgger).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

python -m bc.train                     # expert demos (first run) + BC              ~1 min
python -m bc.dagger                    # DAgger                                     ~18 min
python -m rl.train_ppo                 # PPO, 2 M steps                             ~26 min
python -m rl.train_sac_her             # SAC + HER, 1 M steps                       ~1.5 h
python -m eval.benchmark               # all tables on 500 ID + 500 OOD test seeds ~5 min
python -m eval.ablations --bc-data     # BC data-size ablation (+ evaluates checkpoints/ablations/)
python -m rl.train_ppo --no-reach --out checkpoints/ablations/ppo_noreach.pt
python -m rl.train_sac_her --no-her --out checkpoints/ablations/sac_noher.pt
python -m eval.plots                   # learning curves, DAgger, BC loss
python -m eval.video                   # side-by-side GIF/MP4 (add --ood, or --evolution)
pytest                                 # tests
```

Times measured on a 4-vCPU cloud machine without GPU. Rendering needs an OpenGL backend: on a headless Linux
machine set `MUJOCO_GL=egl` (the video script does this by default). On macOS/Windows the default works.

The trained checkpoints are committed in `checkpoints/`, so `eval.benchmark` and `eval.video` work without
retraining. Docker: `docker build -f docker/Dockerfile -t arm-push . && docker run --rm arm-push`.

## Repository layout

```
assets/       Panda MJCF (from MuJoCo Menagerie, Apache-2.0) + pushing scene
env/          Gymnasium env, differential IK, scenarios, seeds, flat-observation wrapper, rollout
expert/       scripted pushing expert
models/       shared policy MLP, common checkpoint format
bc/           demonstration collection, behaviour cloning, DAgger
rl/           PPO and SAC+HER (SB3), features extractor, export to the common format, validation callback
eval/         metrics, benchmark, ablations, plots, videos
docker/       CPU image (headless EGL rendering)
tests/        Gymnasium API, IK tracking, contact stability, expert, network, exact SB3 export, metrics
checkpoints/  trained policies (+ PPO snapshots, training logs)
results/      tables, figures, GIFs, MP4s
```

## Limitations and next steps

- **Planar task with a rod, not a gripper.** Fixed tip height and a 2-D action keep the problem small enough for a
  laptop. Next: full 3-D end-effector control, a gripper, pick-and-place.
- **State, not pixels.** Box pose comes from the simulator (with optional noise). A real setup needs perception
  (camera + pose estimation, or an image-based policy).
- **One training seed per method** (see protocol). PPO and DAgger over 3+ seeds would add training-variance error bars.
- **OOD is one hand-picked shift.** Other shifts (box shape, table friction map, actuator gains) could rank the
  methods differently. A natural follow-up is DAgger or BC with domain randomisation over mass/friction, to test
  whether the BC/DAgger gap is about coverage (hypothesis above).
- **The expert is brittle under noise.** Filtering the observations or adding hysteresis would likely fix the
  20 mm collapse. I left it as is because it shows how learned policies smooth hard decision boundaries.
- **Sim only.** No sim-to-real transfer attempted. The control interface (Cartesian velocity → IK → joint position
  targets) is the one a real Panda exposes through `franka_ros`/`libfranka` impedance or position control.

## Credits

- Franka Emika Panda model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (`franka_emika_panda`, Apache-2.0, see `assets/panda/LICENSE`).
- Task API modelled on [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) `FetchPush`.
- Algorithms: [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (PPO, SAC, HER).
  DAgger: Ross, Gordon & Bagnell, AISTATS 2011. HER: Andrychowicz et al., NeurIPS 2017. Reward shaping: Ng, Harada &
  Russell, ICML 1999.
