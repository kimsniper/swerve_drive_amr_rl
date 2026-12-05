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

import numpy as np

from swerve_drive_amr.controllers import (
    PathPreviewController,
)
from swerve_drive_amr.evaluation.baselines import (
    create_random_environment,
    evaluate_episode,
    summarize_results,
    write_results,
)


OUTPUT_ROOT = Path(
    "/tmp/swerve_controller_evaluation_test"
)

if OUTPUT_ROOT.exists():
    shutil.rmtree(OUTPUT_ROOT)

environment = create_random_environment()
controller = PathPreviewController()

try:
    horizon = int(
        environment.envs[0]
        .unwrapped.max_episode_steps
    )

    result = evaluate_episode(
        policy_type="path_preview",
        seed=100,
        vector_environment=environment,
        controller=controller,
    )
finally:
    environment.close()

print(
    f"controller_result={result}"
)

assert result.policy_type == "path_preview"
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
    [result]
)

assert summary["episodes"] == 1
assert summary["collisions"] in {
    0,
    1,
}
assert summary["successes"] in {
    0,
    1,
}
assert summary["truncations"] in {
    0,
    1,
}

output_path = (
    OUTPUT_ROOT
    / "path_preview_controller.csv"
)

write_results(
    output_path,
    [result],
)

assert output_path.is_file()

try:
    invalid_environment = (
        create_random_environment()
    )

    try:
        evaluate_episode(
            policy_type="invalid",
            seed=100,
            deterministic_model=object(),
            vector_environment=(
                invalid_environment
            ),
            controller=(
                PathPreviewController()
            ),
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Conflicting action providers "
            "were accepted."
        )
    finally:
        invalid_environment.close()
finally:
    shutil.rmtree(
        OUTPUT_ROOT,
        ignore_errors=True,
    )

print(
    "Controller evaluation smoke test passed."
)
