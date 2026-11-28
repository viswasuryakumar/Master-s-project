# Evaluation metric conventions

Anomalous is the positive class. Normal is the negative class.

| Outcome | Reference | Prediction |
|---|---|---|
| TP | anomalous | anomalous |
| FP | normal | anomalous |
| TN | normal | normal |
| FN | anomalous | normal |

Let `N = TP + FP + TN + FN` for the evaluated cohort.

| Metric | Formula |
|---|---|
| Accuracy | `(TP + TN) / N` |
| Precision | `TP / (TP + FP)` |
| Recall | `TP / (TP + FN)` |
| F1 | `2 TP / (2 TP + FP + FN)` |
| Specificity | `TN / (TN + FP)` |
| Negative predictive value | `TN / (TN + FN)` |
| False positive rate | `FP / (FP + TN)` |
| False negative rate | `FN / (FN + TP)` |
| Balanced accuracy | `(recall + specificity) / 2` |
| Anomaly prevalence | `(TP + FN) / N` |

Matthews correlation is `(TP TN - FP FN)` divided by
`sqrt((TP+FN)(TN+FP)(TP+FP)(TN+FN))`.

## Missing outcomes

The saved-report and paired-report modules represent an undefined denominator
as JSON `null`; the UI shows `N/A`. Undefined is different from a measured zero.
For example, no predicted anomalies means precision is undefined, while recall
can still be a measured zero if reference anomalies exist.

The original checkpoint evaluator uses its existing zero-division convention
for precision, recall and F1. Therefore a checkpoint job's summary can show zero
where a re-imported saved report shows `N/A`. Compare confusion counts and
coverage when interpreting this difference.

An unlabeled sequence has no reference label. An abstention has no prediction.
A row can be both unlabeled and abstained; it is excluded once from the evaluated
cohort. Category counts may consequently overlap.

## Small illustrative fixture

This fixture exercises reporting behavior; it is not model-generated evidence:

```csv
sequence_index,label,prediction,score
0,1,1,0.9
1,0,1,0.2
2,1,0,0.8
3,0,0,0.1
```

Original predictions yield `TP=1, FP=1, FN=1, TN=1`, so accuracy, precision,
recall and F1 are all 0.5. Applying threshold 0.5 to the separately supplied
scores produces perfect classifications on this constructed fixture. That
result demonstrates the threshold calculation, not actual model performance.

## Verification commands

Run the reader, metric and checkpoint tests:

```bash
python -m unittest tests.test_predictions tests.test_evaluation_metrics tests.test_checkpoint_inspection
```

Run backend reporting tests with the web package on the import path:

```bash
PYTHONPATH=.:web python -m pytest web/tests/test_evaluation_api.py web/tests/test_paired_api.py web/tests/test_threshold_api.py
```

Run frontend tests and the production build from `web/frontend`:

```bash
npm test
npm run build
```

API orchestration tests use controlled fixtures and stubbed evaluators. Frontend
rendering tests check generated markup. These checks do not substitute for a
real checkpoint run, interactive browser testing, or a representative benchmark.
