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

"""Adapter for prediction-compatible RL policies."""

from swerve_drive_amr.controllers.base import (
    Controller,
    validate_action,
    validate_observation,
)


class PolicyController(Controller):
    """Wrap an object exposing the SB3 ``predict`` contract."""

    def __init__(
        self,
        model,
        deterministic=True,
    ):
        if not callable(
            getattr(model, "predict", None)
        ):
            raise TypeError(
                "Policy model must provide a "
                "callable predict method."
            )

        self.model = model
        self.deterministic = bool(
            deterministic
        )

    def act(self, observation):
        normalized_observation = (
            validate_observation(observation)
        )

        action, _ = self.model.predict(
            normalized_observation,
            deterministic=self.deterministic,
        )

        return validate_action(action)
