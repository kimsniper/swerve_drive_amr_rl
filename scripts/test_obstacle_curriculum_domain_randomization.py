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

from pathlib import Path
import sys

from gymnasium.utils.env_checker import check_env
import numpy as np
from stable_baselines3.common.env_checker import (
    check_env as check_sb3_env,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rl_amr_sim.envs.obstacle_curriculum_amr_navigation_env import (
    ObstacleCurriculumAMRNavigationEnv,
)


def make_environment(scale_range=(0.90, 1.10)):
    return ObstacleCurriculumAMRNavigationEnv(
        wheel_friction_scale_range=scale_range,
    )


first = make_environment()
second = make_environment()

try:
    first_observation, first_info = first.reset(seed=17)
    repeated_observation, repeated_info = first.reset(
        seed=17
    )
    second_observation, second_info = second.reset(
        seed=17
    )

    assert first_observation.shape == (51,)
    assert first.observation_space.shape == (51,)
    assert first.action_space.shape == (3,)

    np.testing.assert_allclose(
        first_observation,
        repeated_observation,
    )
    np.testing.assert_allclose(
        first_observation,
        second_observation,
    )
    np.testing.assert_allclose(
        first_info["wheel_friction_scales"],
        repeated_info["wheel_friction_scales"],
    )
    np.testing.assert_allclose(
        first_info["wheel_friction_scales"],
        second_info["wheel_friction_scales"],
    )
    np.testing.assert_allclose(
        first_info["wheel_friction_coefficients"],
        repeated_info["wheel_friction_coefficients"],
    )
    np.testing.assert_allclose(
        first_info["wheel_friction_coefficients"],
        second_info["wheel_friction_coefficients"],
    )

    scales = first_info["wheel_friction_scales"]
    coefficients = first_info[
        "wheel_friction_coefficients"
    ]

    assert scales.shape == (4,)
    assert coefficients.shape == (4, 3)
    assert np.all(scales >= 0.90)
    assert np.all(scales <= 1.10)

    np.testing.assert_allclose(
        coefficients[:, 0],
        first.nominal_wheel_friction[:, 0]
        * scales,
    )
    np.testing.assert_allclose(
        coefficients[:, 1:],
        first.nominal_wheel_friction[:, 1:],
    )

    _, varied_info = first.reset(seed=18)

    if np.allclose(
        scales,
        varied_info["wheel_friction_scales"],
    ):
        raise AssertionError(
            "Different seeds produced identical scales"
        )

    print(f"seed_17_scales={scales.tolist()}")
    print(
        "seed_18_scales="
        f"{varied_info['wheel_friction_scales'].tolist()}"
    )
    print("Seed reproducibility and variation passed.")
finally:
    first.close()
    second.close()


nominal = make_environment((1.0, 1.0))

try:
    _, nominal_info = nominal.reset(seed=3)

    np.testing.assert_allclose(
        nominal_info["wheel_friction_scales"],
        np.ones(4),
    )
    np.testing.assert_allclose(
        nominal_info["wheel_friction_coefficients"],
        nominal.nominal_wheel_friction,
    )

    print("Nominal fixed-range restoration passed.")
finally:
    nominal.close()


low = make_environment((0.90, 0.90))
high = make_environment((1.10, 1.10))

try:
    _, low_info = low.reset(seed=5)
    _, high_info = high.reset(seed=5)

    np.testing.assert_allclose(
        low_info["wheel_friction_scales"],
        np.full(4, 0.90),
    )
    np.testing.assert_allclose(
        high_info["wheel_friction_scales"],
        np.full(4, 1.10),
    )

    np.testing.assert_allclose(
        low.model.geom_friction[
            low.wheel_geom_ids,
            0,
        ],
        low.nominal_wheel_friction[:, 0] * 0.90,
    )
    np.testing.assert_allclose(
        high.model.geom_friction[
            high.wheel_geom_ids,
            0,
        ],
        high.nominal_wheel_friction[:, 0] * 1.10,
    )

    print("Environment isolation passed.")
finally:
    low.close()
    high.close()


for invalid_range in (
    (0.0, 1.0),
    (-0.1, 1.0),
    (1.1, 0.9),
    (1.0,),
):
    try:
        make_environment(invalid_range)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid range accepted: "
            f"{invalid_range}"
        )

print("Invalid-range validation passed.")

check_env(
    make_environment(),
    skip_render_check=True,
)
check_sb3_env(
    make_environment(),
    warn=True,
)

print(
    "Four-module wheel-friction domain "
    "randomization tests passed."
)
