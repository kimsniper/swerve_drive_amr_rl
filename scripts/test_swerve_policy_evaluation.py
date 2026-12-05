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
import shutil
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from swerve_drive_amr.evaluation.baselines import (
    create_random_environment,
    create_untrained_policy,
    evaluate_episode,
    summarize_results,
    write_results,
)


OUTPUT_ROOT = Path(
    "/tmp/swerve_policy_evaluation_test"
)

if OUTPUT_ROOT.exists():
    shutil.rmtree(OUTPUT_ROOT)

model, untrained_environment = (
    create_untrained_policy(
        seed=0,
        device="cpu",
    )
)
random_environment = (
    create_random_environment()
)

untrained_horizon = int(
    untrained_environment.envs[0]
    .unwrapped.max_episode_steps
)
random_horizon = int(
    random_environment.envs[0]
    .unwrapped.max_episode_steps
)

untrained_result = evaluate_episode(
    policy_type="untrained",
    seed=100,
    deterministic_model=model,
    vector_environment=(
        untrained_environment
    ),
)

random_result = evaluate_episode(
    policy_type="random",
    seed=100,
    vector_environment=random_environment,
)

untrained_environment.close()
random_environment.close()

for result, horizon in (
    (
        untrained_result,
        untrained_horizon,
    ),
    (
        random_result,
        random_horizon,
    ),
):
    assert result.steps > 0
    assert result.steps <= horizon
    assert np.isfinite(
        result.final_distance_to_goal
    )
    assert np.isfinite(
        result.final_goal_heading_error
    )
    assert np.isfinite(
        result.path_length
    )
    assert np.isfinite(
        result.mean_path_error
    )
    assert np.isfinite(
        result.maximum_path_error
    )
    assert np.isfinite(
        result.minimum_obstacle_distance
    )
    assert np.isfinite(
        result.mean_action_change
    )
    assert np.isfinite(
        result.lateral_action_fraction
    )

summary = summarize_results(
    [
        untrained_result,
        random_result,
    ]
)

assert summary["episodes"] == 2

write_results(
    OUTPUT_ROOT / "results.csv",
    [
        untrained_result,
        random_result,
    ],
)

assert (
    OUTPUT_ROOT / "results.csv"
).is_file()

print("Untrained result:", untrained_result)
print("Random result:", random_result)
print("Combined summary:", summary)

shutil.rmtree(OUTPUT_ROOT)

print(
    "Swerve policy evaluation harness passed."
)
