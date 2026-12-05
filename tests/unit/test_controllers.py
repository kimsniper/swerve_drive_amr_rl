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

import numpy as np

from swerve_drive_amr.controllers import (
    PathPreviewController,
    PathPreviewControllerConfig,
    PolicyController,
    RandomController,
    validate_action,
    validate_observation,
)


class FakePolicy:
    def __init__(self, action):
        self.action = action
        self.calls = []

    def predict(
        self,
        observation,
        deterministic,
    ):
        self.calls.append(
            (
                observation.copy(),
                deterministic,
            )
        )

        return self.action, None


observation = np.zeros(
    15,
    dtype=np.float32,
)
observation[5] = 1.0
observation[13] = 1.0

validated_observation = (
    validate_observation(observation)
)

assert validated_observation.shape == (15,)
assert (
    validated_observation.dtype
    == np.float32
)

clipped_action = validate_action(
    [2.0, -2.0, 0.5]
)

np.testing.assert_allclose(
    clipped_action,
    [1.0, -1.0, 0.5],
)

for invalid_observation in (
    [],
    [[0.0, 0.0]],
    [0.0, np.nan],
):
    try:
        validate_observation(
            invalid_observation
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid observation was accepted."
        )

for invalid_action in (
    [0.0, 0.0],
    [0.0, 0.0, np.inf],
    [[0.0, 0.0], [0.0, 0.0]],
):
    try:
        validate_action(invalid_action)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid action was accepted."
        )

random_controller = RandomController(
    seed=17
)
first_random_action = (
    random_controller.act(observation)
)
second_random_action = (
    random_controller.act(observation)
)

assert first_random_action.shape == (3,)
assert second_random_action.shape == (3,)
assert np.all(
    first_random_action >= -1.0
)
assert np.all(
    first_random_action <= 1.0
)
assert not np.array_equal(
    first_random_action,
    second_random_action,
)

random_controller.reset()

np.testing.assert_array_equal(
    random_controller.act(observation),
    first_random_action,
)

fake_policy = FakePolicy(
    np.array(
        [[1.5, -1.5, 0.25]],
        dtype=np.float32,
    )
)
policy_controller = PolicyController(
    model=fake_policy,
    deterministic=True,
)
policy_action = policy_controller.act(
    observation
)

np.testing.assert_allclose(
    policy_action,
    [1.0, -1.0, 0.25],
)

assert len(fake_policy.calls) == 1
assert fake_policy.calls[0][1] is True

path_controller = (
    PathPreviewController()
)

path_observation = observation.copy()
path_observation[0] = 0.25
path_observation[1] = -0.10
path_observation[4] = np.sin(0.5)
path_observation[5] = np.cos(0.5)
path_observation[13] = 1.0

path_action = path_controller.act(
    path_observation
)

np.testing.assert_allclose(
    path_action,
    [0.5, -0.2, 0.4],
    atol=1e-6,
)

goal_observation = observation.copy()
goal_observation[2] = 0.20
goal_observation[3] = -0.10
goal_observation[13] = 0.10
goal_observation[14] = 0.25

goal_action = path_controller.act(
    goal_observation
)

np.testing.assert_allclose(
    goal_action,
    [0.30, -0.15, 0.25],
    atol=1e-6,
)

for invalid_config in (
    {
        "path_position_gain": 0.0,
    },
    {
        "goal_capture_distance": -1.0,
    },
):
    try:
        PathPreviewControllerConfig(
            **invalid_config
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid controller configuration "
            "was accepted."
        )

print("Controller unit tests passed.")
