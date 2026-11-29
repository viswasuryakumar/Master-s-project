"""Execute an explicitly requested checkpoint evaluation."""
import json
from pathlib import Path


class ProgressLoader:
    def __init__(self, loader, callback):
        self.loader = loader
        self.dataset = loader.dataset
        self.callback = callback

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        completed = 0
        for batch in self.loader:
            yield batch
            completed += len(batch['seq_positions']) + 1
            self.callback(completed, len(self.dataset))


def run_evaluation(settings, progress):
    # Import neural-network dependencies only after a job is explicitly started.
    import torch
    from customDataset import CustomDataset
    from model import LogAnomalyModel
    from eval import build_eval_dataloader, evalModel

    dataset = CustomDataset(settings['data'], max_samples=settings['limit'])
    if not len(dataset):
        raise ValueError('The evaluation dataset is empty.')
    progress(0, len(dataset))
    device = torch.device(settings['device'])
    model = None
    try:
        model = LogAnomalyModel(
            settings['bert_path'], settings['llama_path'], ft_path=settings['checkpoint'],
            is_train_mode=False, device=device,
        )
        loader = build_eval_dataloader(dataset, model.Bert_tokenizer, batch_size=settings['batch_size'])
        output = Path(settings['output_dir'])
        output.mkdir(parents=True, exist_ok=True)
        metrics = evalModel(model, ProgressLoader(loader, progress), device=device, output_dir=output)
        (output / 'run.json').write_text(json.dumps(settings, indent=2) + '\n')
        return metrics
    finally:
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        elif device.type == 'mps':
            torch.mps.empty_cache()
