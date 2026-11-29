# Thunderbird BERT message encoder adapter

Encodes individual log messages before their representations pass through the projection layer.
This directory contains adapter weights, not a complete base model.

| Setting | Value |
|---|---|
| Adapter type | LORA |
| Rank | 4 |
| Scaling alpha | 32 |
| Dropout | 0.01 |
| Target modules | query, value |
| Task | FEATURE_EXTRACTION |

`adapter_config.json` defines the adapter configuration.
`adapter_model.safetensors` stores its learned parameters.

The checkpoint loader combines this adapter with its base model, the other
adapter directory, and `../projector.pt`. Base-model paths are supplied when
constructing `LogAnomalyModel` or through the evaluation command.

From the project root, check the evaluation inputs with:

```bash
python eval.py --dataset Thunderbird --check-only
```
