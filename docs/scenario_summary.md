# Scenario summaries

The evaluation `summary.json` file includes overall policy results in
`policies` and per-scenario results in `scenarios`.

Scenario results are grouped by policy and scenario name:

- `straight`
- `single_turn`
- `s_curve`
- `randomized_curve`

Only scenarios represented in the evaluation seeds are included.

Each scenario entry uses the same metrics as an overall policy summary,
including episode counts, outcome rates, steps, path measurements,
obstacle clearance, action change, and lateral-action use.

The sum of scenario episode counts for one policy must match that
policy's overall episode count.
