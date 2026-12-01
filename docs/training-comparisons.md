# Comparing recorded training runs

Keep each run's `training.json` in a distinct output directory before launching
another run. A history is a record of training epochs; it does not replace a
held-out prediction evaluation.

## Command line

```bash
python -m evaluation.training_report outputs/run-a/training.json
python -m evaluation.training_report outputs/run-a/training.json \
  --compare outputs/run-b/training.json --output outputs/reports/training-diff.json
python -m evaluation.training_report outputs/run-a/training.json \
  --format csv --output outputs/reports/training-summary.csv
```

Reports are written atomically and cannot overwrite either input file. Exit 0
means report generation succeeded; exit 2 indicates invalid metadata or an I/O
error. CSV uses field/value rows; nested arrays are JSON in the value column.

The comparison aligns stages by name and epochs by their recorded number.
An epoch present on only one side retains a null delta. Differences always use
**right minus left**. Negative loss deltas indicate a lower recorded loss on
the right, without claiming better anomaly detection. Final-loss deltas can
compare different epoch counts, so inspect common epochs and training totals.

Configuration rows distinguish matched, different, and missing values. An
explicit null checkpoint setting means training started without a supplied
checkpoint; an absent field means the setting was not recorded. Even matching
settings do not establish identical file contents, hardware behavior, or base
weights. Different seeds, sampling settings, data, or learning rates can affect
loss curves.

## Dashboard

The training comparison panel accepts two local training JSON files. It sends
metadata to the comparison API and never starts training or loads weights.
Select the left baseline and right candidate, then compare. Changing either
file discards the previous result. The table shows aligned epoch losses and
training-token accuracy differences, with configuration warnings above it.

These metrics describe training. Use saved prediction reports and paired
sequence evaluation to assess held-out accuracy, recall, and false positives.
