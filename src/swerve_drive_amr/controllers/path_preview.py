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

"""Deterministic holonomic path-preview controller."""

from dataclasses import dataclass

import numpy as np

from swerve_drive_amr.controllers.base import (
    Controller,
    validate_action,
    validate_observation,
)


BASE_OBSERVATION_SIZE = 15


@dataclass(frozen=True)
class PathPreviewControllerConfig:
    """Gains and switching threshold for path tracking."""

    path_position_gain: float = 2.0
    path_heading_gain: float = 0.8
    goal_position_gain: float = 1.5
    goal_heading_gain: float = 1.0
    goal_capture_distance: float = 0.35

    def __post_init__(self):
        positive_fields = (
            "path_position_gain",
            "path_heading_gain",
            "goal_position_gain",
            "goal_heading_gain",
            "goal_capture_distance",
        )

        for field_name in positive_fields:
            value = float(
                getattr(self, field_name)
            )

            if (
                not np.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(
                    f"{field_name} must be finite "
                    "and greater than zero."
                )


class PathPreviewController(Controller):
    """Convert the base observation into a normalized action.

    Observation indices are defined by ``AMRNavigationEnv``:

    - 0, 1: robot-frame path-preview position;
    - 2, 3: robot-frame goal position;
    - 4, 5: sine and cosine of path-heading error;
    - 13: normalized remaining path distance;
    - 14: normalized final goal-heading error.
    """

    def __init__(self, config=None):
        self.config = (
            config
            if config is not None
            else PathPreviewControllerConfig()
        )

    def act(self, observation):
        state = validate_observation(
            observation
        )

        if state.size < BASE_OBSERVATION_SIZE:
            raise ValueError(
                "Path-preview controller requires "
                "at least 15 observation values; "
                f"received {state.size}."
            )

        path_heading_error = float(
            np.arctan2(
                state[4],
                state[5],
            )
        )
        remaining_path_distance = max(
            0.0,
            float(state[13]),
        )

        if (
            remaining_path_distance
            <= self.config.goal_capture_distance
        ):
            action = np.array(
                [
                    (
                        self.config
                        .goal_position_gain
                        * state[2]
                    ),
                    (
                        self.config
                        .goal_position_gain
                        * state[3]
                    ),
                    (
                        self.config
                        .goal_heading_gain
                        * state[14]
                    ),
                ],
                dtype=np.float32,
            )
        else:
            action = np.array(
                [
                    (
                        self.config
                        .path_position_gain
                        * state[0]
                    ),
                    (
                        self.config
                        .path_position_gain
                        * state[1]
                    ),
                    (
                        self.config
                        .path_heading_gain
                        * path_heading_error
                    ),
                ],
                dtype=np.float32,
            )

        return validate_action(action)
