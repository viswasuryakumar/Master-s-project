# Model evaluation workflows

## Evaluation workspace

Open the **Evaluation** navigation item in the web application. It provides
saved-prediction reporting, model readiness, checkpoint jobs, classification
inspection, paired-run comparisons, supplied-score analysis and training history.

Saved-prediction reports do not load a model. Checkpoint evaluation jobs do.
The live-monitoring simulation is a separate workflow.

## Start the application

From the `web` directory, install the dependencies in `requirements.txt` and
build `frontend` using its package scripts. Start the application with:

```bash
./run.sh
```

Frontend-only development uses the existing Vite development server and proxy.

## Inspect checkpoint readiness

Choose a dataset and device in the readiness panel. The API equivalent is:

```bash
curl 'http://127.0.0.1:8000/api/evaluation/readiness?dataset=Liberty&device=auto'
```

The server inspects model configuration, tokenizer files, weight-file presence,
adapter headers and configured dimensions. A `files_ready` response means these
checks passed. It does not establish that the quantization backend works, that
sufficient memory is available, or that inference succeeds.

Server configuration:

| Variable | Default relative to project root |
|---|---|
| `MODEL_ROOT` | `models` |
| `CHECKPOINT_ROOT` | project root |
| `EVALUATION_DATA_ROOT` | `data` |
| `EVALUATION_OUTPUT_ROOT` | `outputs/evaluation_jobs` |
| `EVALUATION_TRAINING_ROOT` | `outputs/training` |

Each dataset checkpoint uses `ft_model_<dataset>/Bert_ft`, `Llama_ft` and
`projector.pt`. The test file is `data/<dataset>/test.csv` under the configured
input root. Paths are configured on the server, not supplied by the browser.

## Run an explicit checkpoint evaluation

Start with a small sequence limit and batch size one. Checkpoint loading and
inference begin only when a job is submitted:

```bash
curl -X POST http://127.0.0.1:8000/api/evaluation/jobs \
  -H 'Content-Type: application/json' \
  -d '{"dataset":"Liberty","device":"auto","limit":20,"batch_size":1}'
```

The returned job has its own identifier. The UI polls job history, so there is
no need to repeatedly submit the same request.

One worker runs evaluations serially. At most three jobs may be queued or
running. A full queue returns HTTP 429. Keep one application worker process so
there is one model-execution queue.

Progress counts completed batches. Model loading can take time before the first
batch advances. Successful jobs save `predictions.csv`, `metrics.json` and
`run.json` in their output directory. A failed job has an error, not successful
metrics. Jobs interrupted by a server restart require an explicit retry; they
are not silently marked complete or automatically relaunched.

## Inspect mistakes

Completed jobs expose true positives, false positives, true negatives, false
negatives and excluded outcomes. Select a confusion-matrix cell to filter rows.
Search matches sequence identifiers and generated response text. Pagination
limits the returned rows, while outcome counts describe the complete artifact.

Missing or malformed result artifacts produce an error. They do not become an
empty successful report. Results endpoints read artifacts without modifying them.

## Import saved predictions

CSV columns default to `sequence_index`, `label`, `prediction`, `response`,
`score` and `group`. The first three columns are required. Optional columns can
be mapped or omitted through the upload UI.

Labels accept `0`, `1`, `normal` and `anomalous`, ignoring case. Empty reference
labels and predictions remain missing. Unknown label text is rejected rather
than converted to normal. Quoted multiline responses and UTF-8 identifiers are
supported.

## Compare completed runs

Select two completed jobs with the same dataset profile. Confirm that they use
the same input sequences and identifier mapping. Matching profile names alone
does not establish identical input files.

Comparison aligns records by sequence identifier, not row order. Metrics use
only shared rows with both predictions, both reference labels and consistent
reference labels. Unmatched IDs, missing outcomes and conflicting labels are
reported separately. Metric deltas are **right minus left**. Percentage metric
deltas are displayed in percentage points.

Disagreement examples are capped; summary counts use the full shared cohort.
A descriptive difference is not proof of statistical significance or superiority.

## Analyze supplied scores

A threshold sweep requires an explicit numeric score column and reference
labels. It never derives confidence from a generated class name or explanation.
At threshold `t`, `score >= t` means anomalous. Scores must be finite and lie
between zero and one. Rows without scores or reference labels cannot contribute
to threshold metrics.

The sweep explores the supplied scores; it does not change the original saved
predictions. It does not establish probability calibration. Choosing a threshold
on the test set and then reporting that result as independent test performance
would bias the evaluation. Use a separate validation split for threshold choice.

## Inspect training history

The history view reads `training.json` saved by the training command. Stages
with missing configured epochs are marked incomplete. Class-token accuracy is
a training-token measurement, not held-out sequence accuracy. Compare losses
within the same stage and configuration.

The training command writes its history at the end of the run. An interruption
before that save can leave no history file. The UI reports a missing file rather
than inventing progress or training results.

## Create reports from the terminal

The report command needs only Python's standard library. Run it from the project
root. Replace `outputs/example/predictions.csv` with an existing evaluator export:

```bash
python -m evaluation.report outputs/example/predictions.csv
python -m evaluation.report outputs/example/predictions.csv --output outputs/example/summary.json
python -m evaluation.report outputs/example/predictions.csv --format csv --output outputs/example/summary.csv
```

For a file with `id`, `truth` and `guess` headers, map them explicitly:

```bash
python -m evaluation.report predictions.csv --column identifier=id --column label=truth --column prediction=guess
```

Compare two exports or calculate a supplied-score sweep:

```bash
python -m evaluation.report first.csv --compare second.csv --output comparison.json
python -m evaluation.report predictions.csv --thresholds --output thresholds.json
```

Comparison and threshold modes are mutually exclusive. Report files are replaced
only after successful calculation and serialization. Input prediction files
cannot be selected as output files. The command returns exit code 2 for invalid
input or output errors, allowing automation to stop before using a bad report.
