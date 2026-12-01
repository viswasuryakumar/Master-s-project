# Preparing training experiments

The `experiments` package prepares configuration files and training commands
without importing neural-network libraries. It does not run commands, create
model weights, or choose a device for you.

## Create and inspect settings

```bash
python -m experiments.cli template --output outputs/experiments/baseline.json
python -m experiments.cli inspect outputs/experiments/baseline.json
```

The template mirrors the training entry point's defaults. Paths may be absolute
or relative to the explicit repository root used below. Edit `output_dir` to a
unique directory for each run before starting training. Supported settings use
JSON names such as `batch_size`, `accumulation_steps`, and `learning_rates`.
Unknown names fail instead of being silently ignored.

`epochs` and `learning_rates` each contain four values, in this order:

| Position | Stage |
| --- | --- |
| 1 | Llama adapter |
| 2 | Projector |
| 3 | Projector and BERT adapter |
| 4 | All trainable components |

Zero epochs disable a stage; at least one stage must remain enabled. Learning
rates remain positive even for disabled stages. `max_samples: 0` retains the
training script's uncapped setting. Accumulation steps affect optimizer updates;
the command generator passes the value through rather than estimating runtime.

Inspection includes a deterministic SHA-256 fingerprint of the normalized
settings. It identifies recorded configuration text, not dataset contents,
base weights, code revision, or a complete reproducible execution environment.
Relative and absolute spellings of the same path can have different fingerprints.

## Check inputs and generate a command

```bash
python -m experiments.preflight outputs/experiments/baseline.json --root .
python -m experiments.cli command outputs/experiments/baseline.json --root .
```

The preflight checks the entry point, CSV header and first record, base-model
directories and configuration-file presence, optional adapter structure, and
output-path overlap. A nonempty output directory is blocked to reduce accidental
overwriting. Empty or nonexistent separate output directories are accepted
without creating them. Filesystem permissions can still fail when training runs.

A `checks_passed` result is not runtime readiness: the full dataset, tokenizer
assets, device availability, model compatibility, and both-class support remain
unchecked. No projection checkpoint is deserialized by this tool.

Preflight exits with 0 when its checks pass, 1 when an input check fails, and 2
for invalid configuration or command-level errors. It reports JSON on stdout.

The command action prints a shell-quoted command with resolved paths. Copy and
review it before executing it. Use `--python /path/to/venv/bin/python` to select
a particular interpreter. No subprocess is launched by the generator.

## Compare experiments

```bash
python -m experiments.cli compare outputs/experiments/baseline.json \
  outputs/experiments/candidate.json
```

Comparison shows setting changes after applying defaults; it does not read
model files or predict which configuration will perform better. A successful
comparison exits 0 even when differences exist. Inspect the `matches` field in
automation. The optional `--output` argument saves any CLI result atomically;
existing files and input configurations cannot be overwritten.
