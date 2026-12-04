"""Stage inference checkpoints and a model card for a Hugging Face model repository."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / 'checkpoints'
HUGGINGFACE = ROOT / 'huggingface'
STAGING = HUGGINGFACE / 'upload'
INFERENCE_KEYS = ('state_dict', 'ema', 'predictor_ema', 'global_step', 'epoch',
                  'pytorch-lightning_version')


def export_checkpoint(source, destination):
    # Load the trusted local training file. The exported file supports weights-only loading.
    checkpoint = torch.load(source, map_location='cpu', mmap=True, weights_only=False)
    exported = {key: checkpoint[key] for key in INFERENCE_KEYS if key in checkpoint}
    if not exported.get('state_dict'):
        raise ValueError(f'No model weights in {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        temporary = Path(temp_dir) / destination.name
        torch.save(exported, temporary)
        saved = torch.load(temporary, map_location='cpu', mmap=True, weights_only=True)
        if saved.keys() != exported.keys() or saved['state_dict'].keys() != exported['state_dict'].keys():
            raise ValueError(f'Incomplete inference checkpoint for {source}')
        del saved
        temporary.replace(destination)


def main():
    paths = sorted(CHECKPOINTS.glob('*.ckpt'))
    if not paths:
        raise FileNotFoundError(f'No checkpoints in {CHECKPOINTS}')

    STAGING.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / 'assets' / 'discrete-btm.png', STAGING / 'discrete-btm.png')

    for source in paths:
        relative = source.relative_to(CHECKPOINTS)
        destination = STAGING / relative
        export_checkpoint(source, destination)
        print(f'{relative} ({destination.stat().st_size / 1e9:.2f} GB)', flush=True)

    shutil.copyfile(HUGGINGFACE / 'README.md', STAGING / 'README.md')
    shutil.copyfile(ROOT / 'LICENSE', STAGING / 'LICENSE')
    print(f'Staged {len(paths)} checkpoints in {STAGING}', flush=True)


if __name__ == '__main__':
    main()
