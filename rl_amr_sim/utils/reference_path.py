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


class ReferencePath:

    def __init__(self, points):

        self.points = np.asarray(
            points,
            dtype=np.float64,
        )

        if self.points.ndim != 2 or self.points.shape[1] != 2:
            raise ValueError(
                "Reference path must have shape (N, 2)"
            )

        if len(self.points) < 2:
            raise ValueError(
                "Reference path must contain at least two points"
            )

        self.segments = (
            self.points[1:]
            - self.points[:-1]
        )

        self.segment_lengths = np.linalg.norm(
            self.segments,
            axis=1,
        )

        if np.any(self.segment_lengths <= 0.0):
            raise ValueError(
                "Reference path contains duplicate consecutive points"
            )

        self.segment_directions = (
            self.segments
            / self.segment_lengths[:, None]
        )

        self.cumulative_lengths = np.concatenate(
            (
                np.array([0.0]),
                np.cumsum(self.segment_lengths),
            )
        )

        self.total_length = float(
            self.cumulative_lengths[-1]
        )

    @staticmethod
    def wrap_angle(angle):

        return (
            angle
            + np.pi
        ) % (
            2.0
            * np.pi
        ) - np.pi

    def get_point_at_distance(
        self,
        distance_along_path,
    ):

        clamped_distance = np.clip(
            distance_along_path,
            0.0,
            self.total_length,
        )

        segment_index = int(
            np.searchsorted(
                self.cumulative_lengths,
                clamped_distance,
                side="right",
            )
            - 1
        )

        segment_index = min(
            segment_index,
            len(self.segments) - 1,
        )

        segment_distance = (
            clamped_distance
            - self.cumulative_lengths[
                segment_index
            ]
        )

        segment_ratio = (
            segment_distance
            / self.segment_lengths[
                segment_index
            ]
        )

        point = (
            self.points[segment_index]
            + segment_ratio
            * self.segments[segment_index]
        )

        return (
            float(point[0]),
            float(point[1]),
        )

    def get_tracking_state(
        self,
        robot_x,
        robot_y,
        robot_yaw,
    ):

        robot_position = np.array(
            [
                robot_x,
                robot_y,
            ],
            dtype=np.float64,
        )

        best_distance = np.inf
        best_segment_index = 0
        best_projection = self.points[0]
        best_projection_ratio = 0.0

        for segment_index in range(
            len(self.segments)
        ):

            segment_start = self.points[
                segment_index
            ]

            segment = self.segments[
                segment_index
            ]

            segment_length_squared = float(
                np.dot(
                    segment,
                    segment,
                )
            )

            projection_ratio = float(
                np.dot(
                    robot_position
                    - segment_start,
                    segment,
                )
                / segment_length_squared
            )

            projection_ratio = np.clip(
                projection_ratio,
                0.0,
                1.0,
            )

            projection = (
                segment_start
                + projection_ratio
                * segment
            )

            distance = float(
                np.linalg.norm(
                    robot_position
                    - projection
                )
            )

            if distance < best_distance:

                best_distance = distance

                best_segment_index = (
                    segment_index
                )

                best_projection = (
                    projection
                )

                best_projection_ratio = (
                    projection_ratio
                )

        path_direction = (
            self.segment_directions[
                best_segment_index
            ]
        )

        projection_to_robot = (
            robot_position
            - best_projection
        )

        signed_path_error = float(
            path_direction[0]
            * projection_to_robot[1]
            - path_direction[1]
            * projection_to_robot[0]
        )

        path_heading = float(
            np.arctan2(
                path_direction[1],
                path_direction[0],
            )
        )

        heading_error = self.wrap_angle(
            path_heading
            - robot_yaw
        )

        distance_along_path = (
            self.cumulative_lengths[
                best_segment_index
            ]
            + best_projection_ratio
            * self.segment_lengths[
                best_segment_index
            ]
        )

        remaining_path_distance = max(
            0.0,
            self.total_length
            - distance_along_path,
        )

        return {
            "path_error": best_distance,
            "signed_path_error": (
                signed_path_error
            ),
            "heading_error": heading_error,
            "path_heading": path_heading,
            "nearest_path_x": float(
                best_projection[0]
            ),
            "nearest_path_y": float(
                best_projection[1]
            ),
            "distance_along_path": float(
                distance_along_path
            ),
            "remaining_path_distance": float(
                remaining_path_distance
            ),
            "segment_index": (
                best_segment_index
            ),
        }