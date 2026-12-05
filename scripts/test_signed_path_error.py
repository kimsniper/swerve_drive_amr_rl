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

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from swerve_drive_amr.paths.reference import ReferencePath


def main():

    straight_path = ReferencePath(
        [
            [0.0, 0.0],
            [2.0, 0.0],
        ]
    )

    on_path_state = (
        straight_path.get_tracking_state(
            1.0,
            0.0,
            0.0,
        )
    )

    above_path_state = (
        straight_path.get_tracking_state(
            1.0,
            0.10,
            0.0,
        )
    )

    below_path_state = (
        straight_path.get_tracking_state(
            1.0,
            -0.10,
            0.0,
        )
    )

    print("Straight-path signed errors")

    print(
        f"on_path="
        f"{on_path_state['signed_path_error']:.4f}"
    )

    print(
        f"above_path="
        f"{above_path_state['signed_path_error']:.4f}"
    )

    print(
        f"below_path="
        f"{below_path_state['signed_path_error']:.4f}"
    )

    assert abs(
        on_path_state[
            "signed_path_error"
        ]
    ) < 0.0001

    assert abs(
        above_path_state[
            "signed_path_error"
        ]
        - 0.10
    ) < 0.0001

    assert abs(
        below_path_state[
            "signed_path_error"
        ]
        + 0.10
    ) < 0.0001

    assert np.isclose(
        abs(
            above_path_state[
                "signed_path_error"
            ]
        ),
        above_path_state[
            "path_error"
        ],
    )

    assert np.isclose(
        abs(
            below_path_state[
                "signed_path_error"
            ]
        ),
        below_path_state[
            "path_error"
        ],
    )

    diagonal_path = ReferencePath(
        [
            [0.0, 0.0],
            [1.0, 1.0],
        ]
    )

    diagonal_left_state = (
        diagonal_path.get_tracking_state(
            0.4,
            0.6,
            0.0,
        )
    )

    diagonal_right_state = (
        diagonal_path.get_tracking_state(
            0.6,
            0.4,
            0.0,
        )
    )

    print("\nDiagonal-path signed errors")

    print(
        f"left_side="
        f"{diagonal_left_state['signed_path_error']:.4f}"
    )

    print(
        f"right_side="
        f"{diagonal_right_state['signed_path_error']:.4f}"
    )

    assert (
        diagonal_left_state[
            "signed_path_error"
        ]
        > 0.0
    )

    assert (
        diagonal_right_state[
            "signed_path_error"
        ]
        < 0.0
    )

    assert np.isclose(
        abs(
            diagonal_left_state[
                "signed_path_error"
            ]
        ),
        diagonal_left_state[
            "path_error"
        ],
    )

    assert np.isclose(
        abs(
            diagonal_right_state[
                "signed_path_error"
            ]
        ),
        diagonal_right_state[
            "path_error"
        ],
    )

    print(
        "\nSigned path-error test passed"
    )


if __name__ == "__main__":
    main()