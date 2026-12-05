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

"""Compatibility entry point for single_caster_smooth_curriculum training."""

from swerve_drive_amr.training.profile_runner import run_training_profile


PROFILE_NAME = 'single_caster_smooth_curriculum'


def main():
    return run_training_profile(
        PROFILE_NAME
    )


if __name__ == "__main__":
    main()
