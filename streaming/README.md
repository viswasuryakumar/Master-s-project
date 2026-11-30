# `streaming/` — real-time detection and responsible-line experiments

All scripts run on a laptop CPU from the project root. Use the project's virtual environment: `.venv/bin/python`.

## Set-up (once)
```sh
python3 -m venv .venv
.venv/bin/pip install numpy pandas scikit-learn matplotlib streamlit
# BGL log (57 MB download, 743 MB unpacked), from Loghub on Zenodo (cite Oliner & Stearley 2007, and Loghub)
mkdir -p data && curl -L -o data/BGL_loghub.zip https://zenodo.org/api/records/8196385/files/BGL.zip/content
unzip -o data/BGL_loghub.zip -d data/BGL_full
.venv/bin/python -m streaming.bgl_real parse      # ~15 s: parses 4.7M lines into data/BGL_full/parsed.npz
```
Optional datasets: Hadoop and OpenStack (`data/cloud/`, from the same Zenodo record) and LogChunks (`data/logchunks/`, Zenodo record 3632351).

## Run it live (in this order)
| Step | Command | Time | What it shows |
|---|---|---|---|
| 1 | `.venv/bin/python -m streaming.demo_live` | about 1 minute | Streams unseen BGL messages, raises alarms, names the three most suspect lines per alarm, ticks or crosses each against the answer key |
| 2 | `.venv/bin/python -m streaming.show_results` | instant | Every result table, read from saved files in `docs/` |
| 3 | `.venv/bin/python -m streaming.retrieve_windows` | about 10 seconds | Responsible-line scorers on BGL, recomputed |
| 4 | `.venv/bin/python -m streaming.logchunks_eval repo` | about 1 minute | Same question on real build logs, unseen projects |
| 5 | `.venv/bin/python -m streaming.bgl_latency` | about 2 minutes | Alarm speed and false alarms against the keyword rule |

Slower (run before the meeting, not during): `bgl_real run` (~7 min), `localize` (~5 min), `bgl_recall` (~4 min), `featuresets` (~15 min).
Useful options for the live demo: `--messages 20000` (longer), `--delay 0.1` (slower, easier to follow), `--from-start` (typical stretch instead of one that starts just before the first alert).

## Files
| File | What it does |
|---|---|
| `drain.py` | `DrainLite`: online message-type miner. Masks numbers and hex tokens, groups messages by length and first word, merges similar ones into templates with `<*>` |
| `bgl_real.py` | `parse()` turns BGL.log into arrays (message type, severity, machine, time, alert label). `featurize()` turns windows of messages into four feature groups. `run()` is the main experiment |
| `demo_live.py` | The live terminal demo |
| `show_results.py` | Prints saved results as tables |
| `live.py` | Earlier replay of a two-stage pipeline (cheap detector, then a rule-based explainer) |
| `bgl_identity.py` | Re-tests the machine-identity shortcut with categorical encoding |
| `bgl_latency.py` | Alarm delay and false alarms on alert episodes |
| `bgl_recall.py` | Tunes the alarm cutoff; compares models and previous-window context |
| `featuresets.py` | Compares five kinds of information (templates, severity, timing, event order, text meaning) |
| `localize.py` | Responsible-line scorers plus the remove-the-line faithfulness check |
| `retrieve_windows.py` | Scores lines using similar past windows |
| `line_picker_checks.py` | What a grounding check and a retrieval-based verification add to a line picker with fixed accuracy q = 0.4 and invalid-citation rate h = 0.3 |
| `hadoop_real.py` | Hadoop cluster logs with leave-one-run-out testing |
| `logchunks_eval.py` | Aligns labelled failure chunks to build-log lines and scores the same scorers |
| `fault_streams.py`, `experiment.py`, `report.py` | The first experiment, on log streams built from message templates with injected faults, and its chart |

Results are written to `docs/*.json`. Raw datasets live under `data/` and are ignored by git.
