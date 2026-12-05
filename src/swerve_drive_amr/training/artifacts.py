# Copyright 2026 Mezael Docoy
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Discovery and metadata for PPO training artifacts."""

from dataclasses import asdict
from dataclasses import dataclass
import json
from pathlib import Path
import re


MANIFEST_NAME = "training_manifest.json"

MODEL_PATTERN = re.compile(
    r"(?P<prefix>.+)_(?P<steps>\d+)_steps\.zip"
)
NORMALIZATION_PATTERN = re.compile(
    (
        r"(?P<prefix>.+)_vecnormalize_"
        r"(?P<steps>\d+)_steps\.pkl"
    )
)


@dataclass(frozen=True)
class ArtifactPair:
    """A model and normalization state at one timestep."""

    steps: int
    model_path: Path
    normalization_path: Path

    def __post_init__(self):
        if self.steps <= 0:
            raise ValueError(
                "steps must be greater than zero"
            )

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint is missing: "
                f"{self.model_path}"
            )

        if not self.normalization_path.is_file():
            raise FileNotFoundError(
                "Normalization checkpoint is "
                f"missing: {self.normalization_path}"
            )


@dataclass(frozen=True)
class TrainingManifest:
    """Portable description of one training run."""

    seed: int
    total_timesteps: int
    model_path: str
    normalization_path: str
    latest_checkpoint_model: str | None
    latest_checkpoint_normalization: str | None
    latest_checkpoint_steps: int | None
    evaluation_history_path: str | None = None
    best_model_path: str | None = None
    best_normalization_path: str | None = None
    curriculum_mode: str = "timesteps"
    curriculum_stage: str | None = None
    num_environments: int = 1
    start_method: str = "forkserver"
    ppo_configuration: dict | None = None
    experiment_name: str | None = None
    experiment_configuration_path: str | None = None
    created_from_preset: bool = False

    def __post_init__(self):
        if self.total_timesteps <= 0:
            raise ValueError(
                "total_timesteps must be greater "
                "than zero"
            )

        checkpoint_values = (
            self.latest_checkpoint_model,
            self.latest_checkpoint_normalization,
            self.latest_checkpoint_steps,
        )
        populated = [
            value is not None
            for value in checkpoint_values
        ]

        if any(populated) and not all(populated):
            raise ValueError(
                "Latest checkpoint fields must be "
                "provided together"
            )

        if (
            self.latest_checkpoint_steps is not None
            and self.latest_checkpoint_steps <= 0
        ):
            raise ValueError(
                "latest_checkpoint_steps must be "
                "greater than zero"
            )

        if self.num_environments <= 0:
            raise ValueError(
                "num_environments must be greater than zero"
            )

        if self.start_method not in {
            "forkserver",
            "spawn",
            "fork",
        }:
            raise ValueError(
                "start_method must be forkserver, "
                "spawn, or fork"
            )

        if (
            self.ppo_configuration is not None
            and not isinstance(
                self.ppo_configuration,
                dict,
            )
        ):
            raise TypeError(
                "ppo_configuration must be a mapping"
            )

        if self.curriculum_mode not in {
            "timesteps",
            "performance",
        }:
            raise ValueError(
                "curriculum_mode must be timesteps "
                "or performance"
            )

        if (
            self.curriculum_mode == "performance"
            and self.curriculum_stage is None
        ):
            raise ValueError(
                "Performance curriculum requires "
                "a persisted stage"
            )

        best_values = (
            self.best_model_path,
            self.best_normalization_path,
        )
        best_populated = [
            value is not None
            for value in best_values
        ]

        if (
            any(best_populated)
            and not all(best_populated)
        ):
            raise ValueError(
                "Best model fields must be "
                "provided together"
            )


def discover_checkpoint_pairs(
    checkpoint_directory,
    prefix,
):
    """Return complete checkpoint pairs ordered by step."""

    directory = Path(
        checkpoint_directory
    ).resolve()

    if not directory.is_dir():
        return []

    models = {}
    normalizations = {}

    for path in directory.iterdir():
        model_match = MODEL_PATTERN.fullmatch(
            path.name
        )

        if (
            model_match
            and model_match.group("prefix")
            == prefix
        ):
            models[
                int(model_match.group("steps"))
            ] = path.resolve()
            continue

        normalization_match = (
            NORMALIZATION_PATTERN.fullmatch(
                path.name
            )
        )

        if (
            normalization_match
            and normalization_match.group(
                "prefix"
            )
            == prefix
        ):
            normalizations[
                int(
                    normalization_match.group(
                        "steps"
                    )
                )
            ] = path.resolve()

    paired_steps = sorted(
        set(models) & set(normalizations)
    )

    return [
        ArtifactPair(
            steps=steps,
            model_path=models[steps],
            normalization_path=(
                normalizations[steps]
            ),
        )
        for steps in paired_steps
    ]


def latest_checkpoint_pair(
    checkpoint_directory,
    prefix,
):
    """Return the newest complete checkpoint pair."""

    pairs = discover_checkpoint_pairs(
        checkpoint_directory,
        prefix,
    )

    if not pairs:
        raise FileNotFoundError(
            "No complete checkpoint pair found in "
            f"{Path(checkpoint_directory).resolve()}"
        )

    return pairs[-1]


def write_training_manifest(
    output_directory,
    manifest,
):
    """Write one training manifest atomically."""

    if not isinstance(
        manifest,
        TrainingManifest,
    ):
        raise TypeError(
            "manifest must be a TrainingManifest"
        )

    directory = Path(
        output_directory
    ).resolve()
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / MANIFEST_NAME
    temporary_path = directory / (
        f".{MANIFEST_NAME}.tmp"
    )

    temporary_path.write_text(
        json.dumps(
            asdict(manifest),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)

    return path


def read_training_manifest(
    run_directory,
):
    """Read and validate one training manifest."""

    directory = Path(
        run_directory
    ).resolve()
    path = directory / MANIFEST_NAME

    if not path.is_file():
        raise FileNotFoundError(
            f"Training manifest is missing: {path}"
        )

    values = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )
    manifest = TrainingManifest(**values)

    model_path = (
        directory / manifest.model_path
    ).resolve()
    normalization_path = (
        directory
        / manifest.normalization_path
    ).resolve()

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Manifest model is missing: "
            f"{model_path}"
        )

    if not normalization_path.is_file():
        raise FileNotFoundError(
            "Manifest normalization state is "
            f"missing: {normalization_path}"
        )

    if manifest.evaluation_history_path is not None:
        evaluation_history = (
            directory
            / manifest.evaluation_history_path
        ).resolve()

        if not evaluation_history.is_file():
            raise FileNotFoundError(
                "Manifest evaluation history is "
                f"missing: {evaluation_history}"
            )

    if manifest.best_model_path is not None:
        best_model = (
            directory
            / manifest.best_model_path
        ).resolve()
        best_normalization = (
            directory
            / manifest.best_normalization_path
        ).resolve()

        if not best_model.is_file():
            raise FileNotFoundError(
                "Manifest best model is missing: "
                f"{best_model}"
            )

        if not best_normalization.is_file():
            raise FileNotFoundError(
                "Manifest best normalization is "
                f"missing: {best_normalization}"
            )

    if (
        manifest.latest_checkpoint_steps
        is not None
    ):
        checkpoint_model = (
            directory
            / manifest.latest_checkpoint_model
        ).resolve()
        checkpoint_normalization = (
            directory
            / manifest
            .latest_checkpoint_normalization
        ).resolve()

        if not checkpoint_model.is_file():
            raise FileNotFoundError(
                "Manifest checkpoint model is "
                f"missing: {checkpoint_model}"
            )

        if not checkpoint_normalization.is_file():
            raise FileNotFoundError(
                "Manifest checkpoint "
                "normalization is missing: "
                f"{checkpoint_normalization}"
            )

    return manifest


def resolve_manifest_artifacts(
    run_directory,
):
    """Resolve final model and normalization paths."""

    directory = Path(
        run_directory
    ).resolve()
    manifest = read_training_manifest(
        directory
    )

    return ArtifactPair(
        steps=manifest.total_timesteps,
        model_path=(
            directory / manifest.model_path
        ).resolve(),
        normalization_path=(
            directory
            / manifest.normalization_path
        ).resolve(),
    )
