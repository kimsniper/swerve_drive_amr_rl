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

"""Common controller contract for normalized AMR actions."""

from abc import ABC
from abc import abstractmethod

import numpy as np


ACTION_SIZE = 3
ACTION_MINIMUM = -1.0
ACTION_MAXIMUM = 1.0


def validate_observation(observation):
    """Return a finite one-dimensional float32 observation."""

    array = np.asarray(
        observation,
        dtype=np.float32,
    )

    if array.ndim != 1:
        raise ValueError(
            "Controller observation must be "
            "one-dimensional; received shape "
            f"{array.shape}."
        )

    if array.size == 0:
        raise ValueError(
            "Controller observation must not be empty."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Controller observation contains "
            "nonfinite values."
        )

    return array


def validate_action(action):
    """Return a finite normalized three-element action."""

    array = np.asarray(
        action,
        dtype=np.float32,
    )

    if array.shape == (1, ACTION_SIZE):
        array = array[0]

    if array.shape != (ACTION_SIZE,):
        raise ValueError(
            "Controller action must have shape "
            f"({ACTION_SIZE},); received "
            f"{array.shape}."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Controller action contains nonfinite "
            "values."
        )

    return np.clip(
        array,
        ACTION_MINIMUM,
        ACTION_MAXIMUM,
    ).astype(
        np.float32,
        copy=False,
    )


class Controller(ABC):
    """Produces normalized ``[vx, vy, wz]`` actions."""

    @abstractmethod
    def act(self, observation):
        """Return one normalized action."""

    def reset(self):
        """Reset episode-local controller state."""
