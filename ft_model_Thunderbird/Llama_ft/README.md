# Thunderbird Llama sequence classifier adapter

Uses projected log-message representations to generate a normal or anomalous sequence classification.
This directory contains adapter weights, not a complete base model.

| Setting | Value |
|---|---|
| Adapter type | LORA |
| Rank | 8 |
| Scaling alpha | 16 |
| Dropout | 0.1 |
| Target modules | v_proj, q_proj |
| Task | CAUSAL_LM |

`adapter_config.json` defines the adapter configuration.
`adapter_model.safetensors` stores its learned parameters.

The checkpoint loader combines this adapter with its base model, the other
adapter directory, and `../projector.pt`. Base-model paths are supplied when
constructing `LogAnomalyModel` or through the evaluation command.

From the project root, check the evaluation inputs with:

```bash
python eval.py --dataset Thunderbird --check-only
```
