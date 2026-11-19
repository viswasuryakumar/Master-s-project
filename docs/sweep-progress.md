# Reading saved sweep progress

A sweep plan records intended runs. The progress collector reads each run's
`training.json` from its planned output directory and aligns recorded stages
with configured epoch counts. It never loads a model or starts a process.

```bash
python -m experiments.progress_cli outputs/review/sweep-a/plan.json
python -m experiments.progress_cli outputs/review/sweep-a/plan.json \
  --format csv --output outputs/reports/sweep-a-progress.csv
```

Reports contain per-run stages, seed, dataset, epoch counts, optimizer updates,
target-token totals, and issues. JSON retains stage details; CSV provides one
summary row per run. Existing reports and the plan cannot be overwritten, and
report files must remain outside the training output tree.

| State | Meaning |
| --- | --- |
| pending | The planned output path does not exist |
| output_present | Output exists but there is no saved training history |
| invalid_history | Metadata could not be read, parsed, or interpreted |
| configuration_mismatch | Selected recorded settings differ from the plan |
| incomplete_history | Stage counts differ or required recorded settings are missing |
| history_recorded | Planned epoch counts and selected recorded settings agree |

These are saved-file states, not live process states. In particular, pending
runs might be queued elsewhere, and output-present runs might be running or
interrupted. The training entry point currently saves history after its stages
finish; this view cannot provide live batch progress.

A recorded history does not establish weight integrity, hardware execution, or
held-out model quality. Selected configuration comparisons cover dataset, seed,
epochs, batch size, accumulation steps, and learning rates where recorded; they
do not establish full configuration equality. Use checkpoint integrity tools
and held-out prediction evaluation for those separate checks.

The collector rejects outputs outside the plan's output root, verifies each
run's settings fingerprint, and limits each history read to 8 MiB. Invalid
history in one run remains visible without hiding the other runs.

Exit 0 means the report was generated without invalid, mismatched, or incomplete
histories. Pending and output-present states do not cause a nonzero exit.
Exit 1 means those history issues are present; exit 2 indicates a malformed plan
or command-level read/write error.

## Dashboard configuration

The dashboard lists named bundles under `outputs/review/<bundle>/plan.json` and
reads their histories only under `outputs/training-sweeps` by default. Set
`EXPERIMENT_PLANS_ROOT` and `EXPERIMENT_OUTPUT_ROOT` before starting the backend
to select different local roots. Select a bundle and explicitly refresh to read
saved metadata; the dashboard does not poll training processes.
