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

from swerve_drive_amr.training.train_swerve_obstacle_curriculum_ppo import (
    create_model,
    create_vector_environment,
    load_training_state,
)


root = Path(
    "/tmp/swerve_obstacle_resume_test"
)

if root.exists():
    shutil.rmtree(root)

root.mkdir(
    parents=True,
    exist_ok=False,
)

model_path = root / "model"
normalization_path = (
    root / "vecnormalize.pkl"
)

environment = (
    create_vector_environment(seed=100)
)
model = create_model(
    vector_environment=environment,
    tensorboard_log=None,
    seed=100,
    device="cpu",
)

try:
    model.learn(
        total_timesteps=2048,
        reset_num_timesteps=True,
    )

    initial_timesteps = int(
        model.num_timesteps
    )
    initial_count = float(
        environment.obs_rms.count
    )

    model.save(str(model_path))
    environment.save(
        str(normalization_path)
    )
finally:
    environment.close()

(
    resumed_model,
    resumed_environment,
    raw_wrapper,
) = load_training_state(
    model_path=(
        Path(str(model_path) + ".zip")
    ),
    normalization_path=normalization_path,
    seed=100,
    device="cpu",
)

try:
    loaded_timesteps = int(
        resumed_model.num_timesteps
    )
    loaded_count = float(
        resumed_environment.obs_rms.count
    )

    assert resumed_environment.training
    assert resumed_environment.norm_reward

    resumed_model.learn(
        total_timesteps=2048,
        reset_num_timesteps=False,
    )

    final_timesteps = int(
        resumed_model.num_timesteps
    )
    final_count = float(
        resumed_environment.obs_rms.count
    )

    assert initial_timesteps == 2048
    assert loaded_timesteps == 2048
    assert final_timesteps == 4096
    assert loaded_count == initial_count
    assert final_count > loaded_count

    print(
        f"initial_timesteps="
        f"{initial_timesteps}"
    )
    print(
        f"loaded_timesteps="
        f"{loaded_timesteps}"
    )
    print(
        f"final_timesteps="
        f"{final_timesteps}"
    )
    print(
        f"initial_count={initial_count}"
    )
    print(
        f"loaded_count={loaded_count}"
    )
    print(
        f"final_count={final_count}"
    )
finally:
    resumed_environment.close()
    raw_wrapper.close()
    shutil.rmtree(
        root,
        ignore_errors=True,
    )

print("Obstacle training resume test passed.")
