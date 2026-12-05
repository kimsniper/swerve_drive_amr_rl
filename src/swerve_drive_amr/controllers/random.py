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

"""Seedable normalized random-action controller."""

import numpy as np

from swerve_drive_amr.controllers.base import (
    ACTION_MAXIMUM,
    ACTION_MINIMUM,
    ACTION_SIZE,
    Controller,
    validate_action,
    validate_observation,
)


class RandomController(Controller):
    """Samples normalized actions from a local RNG."""

    def __init__(self, seed=None):
        self._initial_seed = seed
        self._random_generator = (
            np.random.default_rng(seed)
        )

    def act(self, observation):
        validate_observation(observation)

        action = self._random_generator.uniform(
            ACTION_MINIMUM,
            ACTION_MAXIMUM,
            size=ACTION_SIZE,
        )

        return validate_action(action)

    def reset(self):
        self._random_generator = (
            np.random.default_rng(
                self._initial_seed
            )
        )
