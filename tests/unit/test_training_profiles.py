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

from swerve_drive_amr.environments.base import (
    AMRNavigationEnv,
)
from swerve_drive_amr.environments.curriculum import (
    CurriculumAMRNavigationEnv,
)
from swerve_drive_amr.environments.randomized import (
    RandomizedAMRNavigationEnv,
)
from swerve_drive_amr.training.profile_runner import (
    create_model,
    create_vector_environment,
    make_environment,
)
from swerve_drive_amr.training.profiles import (
    TRAINING_PROFILES,
    TrainingProfile,
    get_training_profile,
)


expected = {
    "nominal": (
        "nominal_ppo",
        AMRNavigationEnv,
        3e-4,
        100_000,
    ),
    "curriculum": (
        "nominal_ppo_curriculum",
        CurriculumAMRNavigationEnv,
        3e-4,
        100_000,
    ),
    "randomized": (
        "nominal_ppo_randomized",
        RandomizedAMRNavigationEnv,
        3e-4,
        100_000,
    ),
    "signed_error": (
        "nominal_ppo_signed_error",
        RandomizedAMRNavigationEnv,
        3e-4,
        100_000,
    ),
    "single_caster_smooth_curriculum": (
        (
            "nominal_ppo_single_caster_"
            "smooth_curriculum"
        ),
        CurriculumAMRNavigationEnv,
        2e-4,
        200_000,
    ),
    "smooth_curriculum": (
        "nominal_ppo_smooth_curriculum",
        CurriculumAMRNavigationEnv,
        3e-4,
        100_000,
    ),
}

assert set(TRAINING_PROFILES) == set(
    expected
)

for profile_name, contract in (
    expected.items()
):
    profile = get_training_profile(
        profile_name
    )

    assert profile.name == contract[0]
    assert (
        profile.environment_class
        is contract[1]
    )
    assert np.isclose(
        profile.learning_rate,
        contract[2],
    )
    assert (
        profile.total_timesteps
        == contract[3]
    )
    assert (
        profile.checkpoint_frequency
        == 10_000
    )
    assert (
        profile.network_architecture
        == (64, 64)
    )
    assert profile.norm_observation
    assert not profile.norm_reward

try:
    get_training_profile(
        "missing"
    )
except ValueError:
    pass
else:
    raise AssertionError(
        "Unknown profile was accepted."
    )

invalid_profiles = (
    {
        "name": "",
        "environment_class": (
            AMRNavigationEnv
        ),
    },
    {
        "name": "invalid",
        "environment_class": (
            AMRNavigationEnv
        ),
        "learning_rate": 0.0,
    },
    {
        "name": "invalid",
        "environment_class": (
            AMRNavigationEnv
        ),
        "total_timesteps": 0,
    },
    {
        "name": "invalid",
        "environment_class": (
            AMRNavigationEnv
        ),
        "network_architecture": (),
    },
)

for arguments in invalid_profiles:
    try:
        TrainingProfile(**arguments)
    except (
        TypeError,
        ValueError,
    ):
        pass
    else:
        raise AssertionError(
            "Invalid training profile "
            "was accepted."
        )

nominal_profile = (
    get_training_profile("nominal")
)
monitored_environment = (
    make_environment(nominal_profile)
)

try:
    observation, info = (
        monitored_environment.reset(
            seed=17
        )
    )

    assert observation.shape == (15,)
finally:
    monitored_environment.close()

vector_environment = (
    create_vector_environment(
        nominal_profile
    )
)

try:
    observation = (
        vector_environment.reset()
    )

    assert observation.shape == (1, 15)
    assert (
        vector_environment
        .action_space.shape
        == (3,)
    )

    model = create_model(
        profile=nominal_profile,
        vector_environment=(
            vector_environment
        ),
        tensorboard_log=None,
    )

    action, _ = model.predict(
        observation,
        deterministic=True,
    )

    assert action.shape == (1, 3)
finally:
    vector_environment.close()

print("Training profile unit tests passed.")
