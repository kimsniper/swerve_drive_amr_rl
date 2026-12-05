# Evaluation Outputs

Generated evaluation results and plots are written under this directory and are ignored by Git.

The current swerve-drive policy evaluation implementation is located in:

- `src/swerve_drive_amr/evaluation/baselines.py`

The production classical comparison will use the actual Nav2 DWB controller in the ROS 2 Gazebo stack.

## Evaluate a completed training run

Use `--training-run` with a directory containing
`training_manifest.json`. The evaluator resolves the final PPO model
and matching VecNormalize state.

Explicit `--trained-model` and `--normalization-state` paths remain
available, but cannot be combined with `--training-run`.

See `training.md` for fresh training and checkpoint resume examples.
