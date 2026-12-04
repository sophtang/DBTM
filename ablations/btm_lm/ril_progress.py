"""small persistent progress record for detached rebuttal training jobs."""
import datetime as dt
import json
from pathlib import Path

from lightning.pytorch.callbacks import Callback


class RILProgress(Callback):
    def __init__(self, path, every=25):
        self.path = Path(path)
        self.every = every

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero or trainer.global_step % self.every:
            return
        metrics = {}
        for key, value in trainer.callback_metrics.items():
            if key.startswith('train/') and hasattr(value, 'numel') and value.numel() == 1:
                metrics[key] = float(value.detach().cpu())
        data = {'step': trainer.global_step,
                'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                'metrics': metrics}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(self.path)
