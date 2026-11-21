# Planning training parameter sweeps

Sweep planning expands a small parameter grid into separate run configurations.
It never imports the model or launches training. Review the cost of every run
before executing any generated command.

## Describe a grid

Save this as an experiment specification outside model directories:

```json
{
  "base": {
    "dataset": "Liberty",
    "epochs": [1, 1, 1, 2],
    "max_samples": 1000
  },
  "grid": {
    "seed": [17, 42],
    "batch_size": [2, 4]
  }
}
```

This creates four runs, one for each seed/batch-size combination. Base settings
apply before each grid override. Missing settings use the training configuration
defaults. An empty grid creates one baseline run. A stage-vector choice must be
nested, for example `"epochs": [[1, 0, 0, 0], [0, 1, 0, 0]]`.

```bash
python -m experiments.sweep_cli plan outputs/experiments/grid.json \
  --root . --output-root outputs/training-sweeps \
  --bundle outputs/review/sweep-a
```

Relative CLI paths resolve against the current working directory. Relative
training input paths inside the specification resolve against `--root`.

The default run limit is 128. Use `--maximum-runs` for a different limit up to
1024. The grid size is checked before expansion. Duplicate effective settings
are rejected rather than scheduled multiple times. Different seeds count as
different runs. `output_dir` cannot appear in base or grid settings because the
planner assigns separate output directories.

## Inspect the bundle

A successful export creates:

- `plan.json`: all run settings, stages, fingerprints, and quoted commands.
- `audit.json`: plan consistency and output collision checks.
- `configs/<run-id>.json`: individually loadable training configurations.
- `commands.txt`: one copyable training command per line.

Run identifiers contain the dataset, seed, and a hash prefix derived from
resolved training settings. Changing axis key order does not change the plan.
Paths are part of identity; relocating inputs can change identifiers even if
file contents are identical. The fingerprint does not hash datasets or weights.

Bundle export uses a temporary directory and refuses an existing destination.
Store review bundles outside both training inputs and the training output root.
Commands are plain text for review; the exporter never executes them.

## Audit and run individually

```bash
python -m experiments.sweep_cli audit outputs/review/sweep-a/plan.json
python -m experiments.preflight outputs/review/sweep-a/configs/<run-id>.json --root .
```

Audit checks duplicate IDs/settings, fingerprints, stale commands, nonempty
outputs, nested/equal run outputs, and output overlap with any run's input paths.
It checks the current filesystem, so audit again before executing a saved plan.
A run that already produced files will cause the nonempty-output check to fail;
choose a new run location rather than overwriting it.

Audit does not check training CSV contents, model compatibility, available GPU
memory, or runtime dependencies. The per-run preflight provides additional input
checks without loading models. After reviewing both reports, execute selected
commands manually. Finishing training is separate from planning a sweep.

CLI exit 0 means planning/export succeeded or audit passed; audit exits 1 for
reported issues. Exit 2 indicates invalid input or a command/export error.
