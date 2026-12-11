# Moving-Box Robotic Placement with Guided SAC and TD3

This repository contains the exact simulation, training, evaluation, and plotting
code used for the report **Learning to Place Items into a Moving, Tight-Fit Box
with Deep Reinforcement Learning**.

The task uses a Franka Panda arm in robosuite / MuJoCo. A scripted safety
controller tracks a moving target box and controls release. Guided SAC and Guided
TD3 learn bounded residual Cartesian corrections. Both learned methods use
Hindsight Experience Replay (HER), reward shaping, and a three-stage curriculum.

## Experiment

- Algorithms: Guided SAC+HER, Guided TD3+HER, and a non-learning scripted baseline
- Training interactions: 60,000 per learned method (120,000 total)
- Training seed: 0
- Residual scale: 0.08
- Learning rate: 0.0003
- Batch size: 128
- Discount factor: 0.98
- Learning starts: 500 interactions
- HER relabeled future goals: 4
- Training episode horizon: 220 control steps
- Evaluation episode horizon: 240 control steps
- Final evaluation: 720 episodes per method, 2,160 episodes total

The final evaluation uses six conveyor speeds and six box clearances, with 20
episodes for every speed-clearance-method combination:

- Speeds: 0.035, 0.045, 0.050, 0.055, 0.060, and 0.070 m/s
- Clearances: 0.018, 0.016, 0.014, 0.012, 0.010, and 0.009 m

## Repository layout

- `moving_box_env.py`: custom robosuite / MuJoCo moving-box environment
- `scripted_controller.py`: scripted baseline and safety release controller
- `guided_env.py`: bounded residual-policy wrapper and goal-conditioned interface
- `run_guided_experiments.py`: SAC and TD3 training with HER and curriculum learning
- `evaluate_hard_benchmark.py`: held-out speed-clearance benchmark
- `plot_guided_results.py`: training and method-comparison plots
- `create_presentation_charts.py`: individual report/presentation charts
- `record_comparison_video.py`: native robosuite comparison video
- `validate_setup.py`: installation and environment validation
- `validate_task_physics.py`: grasp, release, and contact checks
- `test_environment.py`, `test_experiment_pipeline.py`: automated checks
- `artifacts/results/guided_long_hard_20261201/`: exact checkpoints, raw data,
  summaries, and figures used in the report

## System requirements

The reported run was produced with Python 3.9 on macOS. MuJoCo off-screen video
recording requires a logged-in graphical session on macOS. Training and CSV-based
plot generation do not require an external dataset.

No dataset download is required. The environment generates all observations and
evaluation data in simulation. The final SAC and TD3 checkpoints used in the
report are stored at:

```text
artifacts/results/guided_long_hard_20261201/models/guided_sac.zip
artifacts/results/guided_long_hard_20261201/models/guided_td3.zip
```

## Setup

Run all commands from the repository root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

If a macOS installation attempts to install optional robosuite GUI dependencies
that are unavailable, install robosuite without optional dependencies and then
install the remaining requirements:

```bash
.venv/bin/python -m pip install --no-deps robosuite==1.5.2
.venv/bin/python -m pip install -r requirements.txt
```

## Validate the setup

```bash
MPLCONFIGDIR=.mplconfig .venv/bin/python validate_setup.py
MPLCONFIGDIR=.mplconfig .venv/bin/python validate_task_physics.py
MPLCONFIGDIR=.mplconfig .venv/bin/python -m pytest -q
```

These checks verify environment creation, observations and actions, grasp and
release physics, contact reporting, and the experiment pipeline.

## Reproduce the reported training run

The following command trains both learned methods for 60,000 interactions each
using seed 0, the hard curriculum, and a residual scale of 0.08:

```bash
MPLCONFIGDIR=.mplconfig .venv/bin/python run_guided_experiments.py \
  --steps 60000 \
  --episodes 10 \
  --residual-scale 0.08 \
  --hard-curriculum \
  --output artifacts/results/reproduced_final
```

The hard curriculum is:

1. 30% of training at 0.025 m/s with 0.025 m clearance
2. 35% of training at 0.040 m/s with 0.016 m clearance
3. 35% of training at 0.055 m/s with 0.012 m clearance

All curriculum stages randomize the box starting position by up to 0.045 m and
conveyor speed by up to 0.003 m/s.

## Reproduce the 2,160-episode evaluation

After training finishes, run:

```bash
MPLCONFIGDIR=.mplconfig .venv/bin/python evaluate_hard_benchmark.py \
  --guided-results artifacts/results/reproduced_final \
  --episodes 20 \
  --residual-scale 0.08 \
  --speeds 0.035,0.045,0.050,0.055,0.060,0.070 \
  --clearances 0.018,0.016,0.014,0.012,0.010,0.009
```

This creates one raw row per evaluation episode and the aggregate method and
condition summaries under `artifacts/results/reproduced_final/hard_benchmark/`.

## Reproduce the report figures

Generate the training curves and general method comparison:

```bash
MPLCONFIGDIR=.mplconfig .venv/bin/python plot_guided_results.py \
  --results-dir artifacts/results/reproduced_final
```

Generate the individual success, conveyor-speed, efficiency, collision, and
threshold charts used in the report:

```bash
MPLCONFIGDIR=.mplconfig .venv/bin/python create_presentation_charts.py \
  --results artifacts/results/reproduced_final
```

The charts are written to:

```text
artifacts/results/reproduced_final/hard_benchmark/presentation_plots/
```

To regenerate figures directly from the checked-in reported data without
retraining, replace `reproduced_final` in the two plotting commands with
`guided_long_hard_20261201`.

## Run the saved policies

The hard-benchmark command above loads the saved SAC and TD3 checkpoints and
evaluates both policies deterministically. To evaluate the checked-in report
checkpoints directly, run:

```bash
MPLCONFIGDIR=.mplconfig .venv/bin/python evaluate_hard_benchmark.py \
  --guided-results artifacts/results/guided_long_hard_20261201 \
  --episodes 20 \
  --residual-scale 0.08 \
  --speeds 0.035,0.045,0.050,0.055,0.060,0.070 \
  --clearances 0.018,0.016,0.014,0.012,0.010,0.009
```

## Record a visual demonstration

Run video generation from a logged-in graphical session so MuJoCo can access the
off-screen rendering context:

```bash
MPLCONFIGDIR=.mplconfig .venv/bin/python record_comparison_video.py \
  --episodes 2 --stride 4 --max-methods 3
```

Video rendering is evidence of behavior and is not required to regenerate the
numerical tables. Generated videos are ignored by Git because they can be large.

## Expected reported results

The checked-in hard benchmark produced:

| Method | Success rate | Successes | Mean rim contacts | Mean episode steps |
|---|---:|---:|---:|---:|
| Guided SAC | 100.0% | 720/720 | 3.2 | 46.3 |
| Guided TD3 | 85.8% | 618/720 | 18.9 | 97.1 |
| Scripted baseline | 80.3% | 578/720 | 13.4 | 108.7 |

Small runtime differences are expected across machines. The checked-in CSV files
and checkpoints are the exact artifacts used for the reported tables and plots.

## Final submitted version

Use the GitHub release/tag shown on the repository's Releases page. The final
commit hash can be obtained with:

```bash
git rev-parse HEAD
```

Do not treat an untagged working tree as the submitted version. Create the final
tag only after confirming that setup, evaluation, and plotting instructions work.
