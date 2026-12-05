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


class NavigationReward:

    def __init__(
        self,
        path_progress_weight=30.0,
        path_regression_weight=30.0,
        minimum_path_progress=0.001,
        progress_shortfall_weight=0.1,
        path_error_weight=1.0,
        heading_error_weight=0.2,
        action_change_weight=0.01,
        time_penalty=0.01,
        goal_reward=100.0,
        goal_distance_progress_weight=10.0,
        goal_heading_alignment_weight=0.05,
        goal_heading_error_weight=0.50,
        goal_alignment_distance=0.70,
    ):

        if path_regression_weight < 0.0:
            raise ValueError(
                "path_regression_weight must be "
                "non-negative"
            )

        if minimum_path_progress < 0.0:
            raise ValueError(
                "minimum_path_progress must be "
                "non-negative"
            )

        if progress_shortfall_weight < 0.0:
            raise ValueError(
                "progress_shortfall_weight must be "
                "non-negative"
            )

        self.path_progress_weight = float(
            path_progress_weight
        )
        self.path_regression_weight = float(
            path_regression_weight
        )
        self.minimum_path_progress = float(
            minimum_path_progress
        )
        self.progress_shortfall_weight = float(
            progress_shortfall_weight
        )

        self.path_error_weight = (
            path_error_weight
        )

        self.heading_error_weight = (
            heading_error_weight
        )

        self.action_change_weight = (
            action_change_weight
        )

        if goal_heading_error_weight < 0.0:
            raise ValueError(
                "goal_heading_error_weight must be "
                "non-negative"
            )

        if goal_alignment_distance <= 0.0:
            raise ValueError(
                "goal_alignment_distance must be "
                "greater than zero"
            )

        self.time_penalty = time_penalty
        self.goal_reward = goal_reward
        self.goal_distance_progress_weight = float(
            goal_distance_progress_weight
        )
        self.goal_heading_alignment_weight = float(
            goal_heading_alignment_weight
        )
        self.goal_heading_error_weight = float(
            goal_heading_error_weight
        )
        self.goal_alignment_distance = float(
            goal_alignment_distance
        )

    def compute(
        self,
        path_progress,
        path_error,
        heading_error,
        action,
        previous_action,
        goal_reached,
        goal_distance_progress=0.0,
        distance_to_goal=None,
        goal_heading_error=0.0,
    ):

        action_change = float(
            np.sum(
                np.square(
                    action
                    - previous_action
                )
            )
        )

        positive_path_progress = max(
            float(path_progress),
            0.0,
        )
        negative_path_progress = max(
            -float(path_progress),
            0.0,
        )

        path_progress_reward = (
            self.path_progress_weight
            * positive_path_progress
        )
        path_regression_penalty = (
            self.path_regression_weight
            * negative_path_progress
        )
        progress_shortfall_penalty = (
            self.progress_shortfall_weight
            * max(
                self.minimum_path_progress
                - float(path_progress),
                0.0,
            )
        )

        path_error_penalty = (
            self.path_error_weight
            * abs(path_error)
        )

        heading_error_penalty = (
            self.heading_error_weight
            * abs(heading_error)
        )

        action_change_penalty = (
            self.action_change_weight
            * action_change
        )

        goal_distance_progress_reward = (
            self.goal_distance_progress_weight
            * goal_distance_progress
        )

        if distance_to_goal is None:
            goal_proximity = 0.0
            goal_heading_alignment_reward = 0.0
            goal_heading_error_penalty = 0.0
        else:
            goal_proximity = float(
                np.clip(
                    (
                        self.goal_alignment_distance
                        - distance_to_goal
                    )
                    / self.goal_alignment_distance,
                    0.0,
                    1.0,
                )
            )
            goal_heading_alignment_score = (
                0.5
                * (
                    1.0
                    + np.cos(goal_heading_error)
                )
            )
            goal_heading_alignment_reward = (
                self.goal_heading_alignment_weight
                * goal_proximity
                * goal_heading_alignment_score
            )
            goal_heading_error_penalty = (
                self.goal_heading_error_weight
                * goal_proximity
                * abs(goal_heading_error)
            )

        goal_bonus = (
            self.goal_reward
            if goal_reached
            else 0.0
        )

        reward = (
            path_progress_reward
            - path_regression_penalty
            - progress_shortfall_penalty
            - path_error_penalty
            - heading_error_penalty
            - action_change_penalty
            - self.time_penalty
            + goal_distance_progress_reward
            + goal_heading_alignment_reward
            - goal_heading_error_penalty
            + goal_bonus
        )

        components = {
            "path_progress_reward": (
                path_progress_reward
            ),
            "path_regression_penalty": (
                path_regression_penalty
            ),
            "progress_shortfall_penalty": (
                progress_shortfall_penalty
            ),
            "path_error_penalty": (
                path_error_penalty
            ),
            "heading_error_penalty": (
                heading_error_penalty
            ),
            "action_change_penalty": (
                action_change_penalty
            ),
            "time_penalty": (
                self.time_penalty
            ),
            "goal_distance_progress_reward": (
                goal_distance_progress_reward
            ),
            "goal_heading_alignment_reward": (
                goal_heading_alignment_reward
            ),
            "goal_heading_error_penalty": (
                goal_heading_error_penalty
            ),
            "goal_bonus": goal_bonus,
        }

        return float(reward), components