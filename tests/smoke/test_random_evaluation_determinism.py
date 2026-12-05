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

from dataclasses import asdict

from swerve_drive_amr.evaluation.baselines import (
    create_random_environment,
    evaluate_episode,
)


def evaluate_random(seed):
    environment = create_random_environment()

    try:
        return evaluate_episode(
            policy_type="random",
            seed=seed,
            vector_environment=environment,
        )
    finally:
        environment.close()


first = evaluate_random(seed=100)
second = evaluate_random(seed=100)
different_seed = evaluate_random(seed=101)

print(f"first={first}")
print(f"second={second}")
print(f"different_seed={different_seed}")

assert first == second
assert asdict(first) == asdict(second)

assert first.policy_type == "random"
assert second.policy_type == "random"
assert different_seed.policy_type == "random"

assert first.seed == 100
assert second.seed == 100
assert different_seed.seed == 101

assert first.steps > 0
assert second.steps > 0
assert different_seed.steps > 0

if first == different_seed:
    raise AssertionError(
        "Different random seeds produced "
        "identical episode results."
    )

print(
    "Random evaluation determinism passed."
)
