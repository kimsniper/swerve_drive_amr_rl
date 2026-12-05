# Project Architecture

## Objective

The project provides a modular reinforcement-learning system for a four-module swerve-drive autonomous mobile robot simulated in MuJoCo.

The project is being migrated from multiple repository-root packages to one installable Python package:

`swerve_drive_amr`

Existing packages remain temporarily available during migration. New implementation must use the new namespace after the owning module has been migrated.

## Package responsibilities

### `controllers`

High-level action producers.

Responsibilities:

- define the common controller interface;
- produce normalized body commands `[vx, vy, wz]`;
- provide deterministic diagnostic controllers;
- wrap trained policies for inference.

Controllers must not write directly to MuJoCo actuators.

### `environments`

Gymnasium environments and task composition.

Responsibilities:

- reset and step lifecycle;
- observation construction;
- action scaling;
- termination and truncation;
- curriculum configuration;
- composition of simulation, sensing, paths, and rewards.

Environment modules must not contain PPO training code.

### `simulation`

Robot and MuJoCo-specific mechanics.

Responsibilities:

- swerve inverse kinematics;
- actuator binding and command application;
- MuJoCo stepping;
- obstacle sensing;
- collision queries;
- model and asset loading.

Simulation modules must not import environments, training, evaluation, or visualization.

### `paths`

Reference-path representation and generation.

Responsibilities:

- polyline geometry;
- path projection;
- preview points;
- signed tracking error;
- scenario and curriculum path generation.

Path modules must remain independent of MuJoCo and PPO.

### `rewards`

Reward calculation.

Responsibilities:

- calculate reward components from explicit inputs;
- report component values for diagnostics;
- validate reward configuration.

Reward modules must not import environments or training code.

### `training`

Training orchestration.

Responsibilities:

- PPO configuration;
- environment factories;
- vectorization and normalization;
- checkpoint and artifact management;
- curriculum-stage execution.

Training modules may depend on environments, but environments must never depend on training.

### `evaluation`

Policy evaluation and metrics.

Responsibilities:

- episode evaluation;
- baseline comparison;
- aggregate metrics;
- report serialization.

Evaluation may depend on controllers and environments.

### `visualization`

Viewer and scene-overlay support.

Responsibilities:

- MuJoCo viewer lifecycle;
- path and goal markers;
- policy playback;
- camera configuration.

Visualization must not own navigation or control algorithms.

## Dependency direction

The intended dependency direction is:

- `controllers` may depend on `paths`;
- `environments` may depend on `simulation`, `paths`, and `rewards`;
- `training` may depend on `environments`;
- `evaluation` may depend on `controllers` and `environments`;
- `visualization` may depend on `controllers` and `environments`;
- `simulation`, `paths`, and `rewards` are leaf packages.

Reverse dependencies are prohibited.

## Assets

MuJoCo XML models will ultimately be installed as package data under an asset directory owned by the new package. Until that migration occurs, existing XML locations remain authoritative.

Asset lookup must eventually use package resources rather than repository-relative or machine-specific paths.

## Tests

Tests are divided into:

- `tests/unit`: pure calculations and isolated components;
- `tests/integration`: environment, MuJoCo, and subsystem integration;
- `tests/smoke`: packaging, training, save/load, and entry-point checks.

Tests must import the installed package and must not modify `sys.path`.

## Migration policy

The migration is incremental:

1. establish packaging and package boundaries;
2. move leaf modules;
3. move environments;
4. consolidate training;
5. consolidate evaluation;
6. add reusable controllers;
7. migrate visualization;
8. migrate assets;
9. remove compatibility namespaces and obsolete files.

Every migration step must preserve validated runtime behavior and pass both the new tests and applicable legacy regressions.
