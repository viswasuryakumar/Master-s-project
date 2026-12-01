# Checkpoint artifact tools

These tools inspect local checkpoint files without loading the model, allocating
GPU memory, or deserializing projection checkpoints. They use Python's standard
library and can run before the machine has model dependencies installed.

## Record a baseline

Run from the repository root:

```bash
python -m evaluation.artifact_cli create ft_model_Liberty \
  --output outputs/integrity/liberty-baseline.json
```

The manifest lists relative filenames, byte counts, and SHA-256 hashes. Files
are read in 1 MiB chunks, so hashing does not require keeping a weight file in
memory. The five required adapter/configuration/projection paths are checked
for presence and missing paths are listed. Additional files such as README
files are included in the manifest too.

Store this baseline outside the checkpoint directory. Creating a baseline does
not modify weights. The command refuses to overwrite an existing baseline.
A manifest records the files as they exist now; it does not establish that those
files came from a trusted training run. Retain a trusted baseline separately
from the files it describes.

## Verify a copy

```bash
python -m evaluation.artifact_cli verify ft_model_Liberty \
  outputs/integrity/liberty-baseline.json --strict \
  --output outputs/integrity/liberty-verification.json
```

Verification distinguishes matched, missing, and changed files. A same-size
byte change still changes the digest. Unexpected files are listed but only
cause a failed verification when `--strict` is supplied. Empty files can match
their baseline; that does not make an empty model artifact usable.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Baseline created, or verification matched the requested policy |
| 1 | Verification found changed/missing files or unexpected files in strict mode |
| 2 | Invalid arguments, malformed manifest, unsafe path, or file read/write error |

Manifest paths must be relative and portable. Parent traversal, absolute paths,
and symbolic links inside checkpoint directories are rejected. Input files
should remain unchanged during the command. Hashing detects changes in file
size or modification time during each read, but it is not a filesystem snapshot
or protection against concurrent malicious replacement.

## Inventory available checkpoints

```bash
python -m evaluation.inventory .
python -m evaluation.inventory . --structure
python -m evaluation.inventory . --format csv --output outputs/checkpoint-inventory.csv
```

Only immediate `ft_model_*` directories are selected. The report includes file
counts, storage totals by extension, missing required paths, and a status for
each checkpoint. A failed directory remains visible and does not prevent other
checkpoints from being listed. Directory symlinks are skipped.

The default inventory only checks file presence and storage; `files_present`
does not mean weights are compatible or nonempty. Add `--structure` to inspect
adapter configuration, tensor headers, ranks, and projector presence using the
existing checkpoint inspector. This still does not deserialize the projector
or confirm base-model compatibility, inference quality, or GPU execution.

Inventory exits with 1 if any discovered checkpoint is incomplete, unreadable,
or structurally invalid. An empty inventory is a valid report with zero
checkpoints. Use the `checkpoint_count` field if automation requires at least
one checkpoint. Exit 2 indicates a command-level failure.

JSON preserves all details. CSV provides checkpoint-level storage and missing
file summaries. Reports must be outside the discovered checkpoint directories
to avoid changing the artifacts being inventoried.
