# Evaluation summary

Policy evaluation writes the episode CSV files and a machine-readable
`summary.json` file in the selected output directory.

The summary contains:

- format version
- starting evaluation seed
- episode count
- model package path, when used
- package experiment name, when used
- summary metrics for every evaluated policy

The policy entries are named:

- `untrained`
- `random`
- `path_preview`
- `trained`, when a trained policy is evaluated

Each policy entry includes outcome counts, rates, mean steps, final
distance, path length, path error, obstacle clearance, action change,
and lateral-action use.

The file is written atomically and ends with a newline.
