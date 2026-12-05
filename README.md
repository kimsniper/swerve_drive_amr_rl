# Swerve-Drive AMR Reinforcement Learning

Reinforcement-learning pipeline for a four-module swerve-drive autonomous mobile robot using MuJoCo, Gymnasium, and Stable-Baselines3.

## Architecture

The learned local-navigation policy outputs body commands:

- `vx`: forward and reverse velocity
- `vy`: lateral velocity
- `wz`: yaw rate

Swerve inverse kinematics convert these commands into four steering targets and four wheel-speed targets. The policy replaces the local navigation decision layer, not the low-level swerve controller.

## Environment

The repository includes:

- An articulated four-module swerve AMR model
- Bounded 15-dimensional nominal observations
- A 51-dimensional obstacle-aware observation with 36 range sectors
- Randomized and curriculum paths
- PPO training and evaluation utilities
- A MuJoCo mapping world matching the Gazebo collision geometry

The Gazebo-equivalent MuJoCo world is:

`src/swerve_drive_amr/assets/mujoco/mapping_world.xml`

It contains four enclosing walls, two box obstacles, and one cylindrical obstacle from the ROS 2 Gazebo mapping world.

## Action Space

The policy action is `[vx, vy, wz]`, normalized to `[-1, 1]` and scaled to:

- `vx`: `-0.35` to `0.35 m/s`
- `vy`: `-0.35` to `0.35 m/s`
- `wz`: `-0.8` to `0.8 rad/s`

## Validation

Core validation scripts include:

- `tests/smoke/test_mujoco.py`
- `tests/unit/test_swerve_kinematics.py`
- `tests/integration/test_swerve_motion.py`
- `tests/integration/test_swerve_environment.py`
- `tests/unit/test_navigation_reward.py`
- `tests/integration/test_curriculum_environment.py`
- `tests/integration/test_mapping_world.py`
- `tests/smoke/test_swerve_training_pipeline.py`
- `tests/smoke/test_swerve_policy_evaluation.py`

## Training

The PPO training entry point is:

`python -m swerve_drive_amr.training.train_swerve_obstacle_curriculum_ppo`

Long training must wait until the combined environment uses `mapping_world.xml` with validated sensing and collision handling for every wall and obstacle.

## Evaluation

The final conventional comparison will use the actual Nav2 DWB local controller in the ROS 2 Gazebo stack. The learned policy and DWB will be compared using matched routes, goals, velocity limits, collision criteria, and evaluation metrics.

## Current Status

Validated:

- Swerve MuJoCo embodiment and kinematics
- Forward, reverse, lateral, diagonal, rotational, and combined motion
- Three-dimensional body action
- Nominal and obstacle-aware observations
- PPO save/load and normalization mechanics
- Gazebo-to-MuJoCo mapping-world geometry parity

Pending:

- Generalized mapping-world range sensing
- Generalized mapping-world collision detection
- World-aware path and goal generation
- Four-module physical domain randomization
- Meaningful PPO training
- Gazebo validation against Nav2 DWB

See `docs/training.md` for fresh training, checkpoint resume, manifests, and trained-policy evaluation.
