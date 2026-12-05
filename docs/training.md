# PPO Training Workflow

## Fresh training

Run:

    python -m swerve_drive_amr.training.train_swerve_obstacle_curriculum_ppo --total-timesteps 1000000 --checkpoint-frequency 100000 --seed 0 --device cpu --output-directory artifacts/training/main --log-directory artifacts/training/main/logs

The run directory contains the final PPO model, the matching
VecNormalize state, checkpoint pairs, TensorBoard logs, and
training_manifest.json.

## Resume the newest checkpoint

Run:

    python -m swerve_drive_amr.training.train_swerve_obstacle_curriculum_ppo --total-timesteps 100000 --checkpoint-frequency 100000 --resume-latest --seed 0 --device cpu --output-directory artifacts/training/main --log-directory artifacts/training/main/logs

For resumed training, --total-timesteps is the number of additional
steps. The model timestep count and normalization statistics continue
from the selected checkpoint.

The --resume-latest option selects the newest complete model and
normalization pair. Incomplete checkpoint files are ignored.

## Resume explicit files

Use --resume-model and --resume-normalization together when a specific
checkpoint pair is required. Do not combine explicit resume paths with
--resume-latest.

## Training manifest

training_manifest.json stores the seed, cumulative timestep count, final
model, final normalization state, and newest complete checkpoint pair.
Artifact paths are relative to the run directory.

## Evaluate a completed run

Run:

    python -m swerve_drive_amr.evaluation.baselines --episodes 20 --seed-start 1000 --device cpu --training-run artifacts/training/main --output-directory artifacts/evaluation/results/main

The evaluator loads the final model and matching normalization state
from the manifest. Explicit --trained-model and --normalization-state
paths remain supported, but cannot be combined with --training-run.

## Periodic evaluation and best model

Training evaluates the deterministic policy on a separate environment.
The evaluation environment receives synchronized normalization
statistics without updating the training statistics.

Configure evaluation with:

- `--evaluation-frequency`
- `--evaluation-episodes`
- `--evaluation-seed-start`

Evaluation outputs are stored under `evaluation/` in the run directory:

- `evaluation_history.jsonl`
- `best_model.zip`
- `best_vecnormalize.pkl`

Best-model selection prioritizes success rate, then lower collision
rate, shorter final goal distance, greater obstacle clearance, and
higher mean reward. The training manifest records these evaluation
artifact paths when periodic evaluation has run.

## Staged obstacle curriculum

Obstacle training advances through four stages:

1. `path_tracking`: straight bypass paths, reduced pose offsets, and
   nominal wheel friction.
2. `simple_bypass`: straight and single-turn paths with moderate
   randomization.
3. `curved_bypass`: adds S-curves and stronger randomization.
4. `full_randomization`: enables every scenario and the configured
   pose, path, and wheel-friction ranges.

`--curriculum-timesteps` sets the cumulative timestep at which the
schedule reaches full randomization. Progress is based on the model
timestep counter, so resumed training continues at the correct stage.

Standalone environment instances retain full-randomization behavior.
The training callback explicitly starts fresh PPO training at curriculum
progress zero.

## Performance-aware promotion

The default `--curriculum-mode timesteps` follows the fixed cumulative
timestep schedule.

Use `--curriculum-mode performance` to advance only after deterministic
evaluation meets the stage threshold for the configured number of
consecutive evaluations:

    --curriculum-mode performance
    --promotion-consecutive-evaluations 2

Promotion requires minimum success rate plus maximum collision and
truncation rates. Failed evaluations reset the consecutive qualifying
count. The final stage never promotes further.

Performance mode applies the same stage to training and evaluation
environments. The current stage is written to `training_manifest.json`
and restored when training resumes from the run directory.

## Parallel training environments

Use multiple environment workers with:

    --num-environments 4
    --start-method forkserver

A single worker remains the default. Multiple workers use a subprocess
vector environment with deterministic worker seeds derived from the
base seed. Worker zero receives the base seed, and each later worker
receives the next integer seed.

Checkpoint and evaluation intervals are specified in aggregate
environment timesteps. The trainer converts those intervals to callback
calls according to the worker count.

The training manifest records `num_environments` and `start_method`.
When `--resume-latest` is used, both values must match the existing run.
Keep the same worker configuration when resuming a parallel run.

## PPO hyperparameters

The trainer exposes `--learning-rate`, `--n-steps`, `--batch-size`,
`--n-epochs`, `--gamma`, `--gae-lambda`, `--clip-range`,
`--ent-coef`, `--vf-coef`, `--max-grad-norm`, and
`--policy-hidden-sizes`.

Hidden layer sizes use comma-separated integers such as `256,256`.
The product of `n_steps` and `num_environments` must be divisible by
`batch_size`.

The complete PPO configuration is stored in `training_manifest.json`.
A `--resume-latest` command must use the same PPO configuration as the
existing run.

## Reproducible experiment configurations

Versioned JSON presets are available in `configs/ppo/`:

- `baseline.json`
- `parallel.json`

Run a preset with `--config`. Use `--experiment-name` to
override the name stored in the preset.

Use `--write-config` to save the complete effective
configuration used for a run.

The training manifest records the experiment name, source
configuration path, and whether the run came from a preset.
