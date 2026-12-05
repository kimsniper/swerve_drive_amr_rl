# Final heading training

A navigation episode succeeds only when the robot is close to the goal
and its final heading is within the configured heading threshold.

The first long training run reached the goal position reliably in many
failed episodes but remained misaligned until the episode limit.

The reward now applies a near-goal final-heading error penalty. The
penalty:

- increases as the robot approaches the goal
- increases with absolute final-heading error
- is inactive outside the goal-alignment distance
- does not change the observation or success thresholds

This gives the policy a direct learning signal to rotate into the final
heading instead of remaining near the goal with the wrong orientation.

Policies trained with the previous reward should be evaluated as
historical baselines. New policies must be trained with the updated
reward before judging the effect.
