import os

import fsspec
import hydra
import lightning as L
import omegaconf
import torch

from dbtm import data
from dbtm.algo import DBTM


def train(config):
    tokenizer = data.get_tokenizer(config)
    logger = None
    if config.get('wandb') is not None:
        logger = L.pytorch.loggers.WandbLogger(
            config=omegaconf.OmegaConf.to_object(config), **config.wandb)
    ckpt_path = None
    if config.checkpointing.resume:
        ckpt_path = config.checkpointing.resume_ckpt_path
        fs, _ = fsspec.core.url_to_fs(ckpt_path)
        if not fs.exists(ckpt_path):
            raise FileNotFoundError(f'no checkpoint to resume at {ckpt_path}')
    callbacks = [hydra.utils.instantiate(cb)
                 for cb in config.get('callbacks', {}).values()]
    train_dl, valid_dl = data.get_dataloaders(config, tokenizer)
    if config.training.finetune_path:
        model = DBTM.load_from_checkpoint(
            config.training.finetune_path, config=config, tokenizer=tokenizer,
            weights_only=False)
    else:
        model = DBTM(config, tokenizer)
    trainer = hydra.utils.instantiate(
        config.trainer, default_root_dir=os.getcwd(), callbacks=callbacks,
        strategy=hydra.utils.instantiate(config.strategy), logger=logger)
    trainer.fit(model, train_dl, valid_dl, ckpt_path=ckpt_path,
                weights_only=False)


@hydra.main(version_base=None, config_path='../configs', config_name='config')
def main(config):
    L.seed_everything(config.seed)
    train(config)


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()
