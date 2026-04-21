import argparse
import os
from omegaconf import OmegaConf
import wandb

from src.trainer import DiffusionTrainer, ScoreDistillationTrainer


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_visualize", action="store_true")
    parser.add_argument("--expdir", type=str, default="", help="Path to the directory to save logs")
    parser.add_argument("--wandb-save-dir", type=str, default=None, help="Path to the directory to save wandb logs")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--tf", action="store_true")

    args, unknown = parser.parse_known_args()

    config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(config, OmegaConf.load(args.config_path))
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(unknown))

    # get the filename of config_path
    config.config_name = os.path.basename(args.config_path).split(".")[0]

    expdir = args.expdir

    config.no_save = args.no_save
    config.no_visualize = args.no_visualize
    config.expdir = expdir
    config.checkpoint_dir = os.path.join(expdir, 'checkpoints')
    config.snapshot_dir = os.path.join(expdir, 'snapshots')
    config.log_dir = os.path.join(expdir, 'logs')
    config.wandb_save_dir = os.path.join(expdir, 'wandb') if args.wandb_save_dir is None else args.wandb_save_dir
    
    config.disable_wandb = args.disable_wandb
    config.tf = args.tf

    os.makedirs(os.path.join(expdir, 'configs'), exist_ok=True)
    OmegaConf.save(config, os.path.join(expdir, 'configs', "training_config.yaml"))

    OmegaConf.set_struct(config, True)
    return config


def main():
    config = parse_config()

    if config.trainer == "diffusion":
        trainer = DiffusionTrainer(config)
    elif config.trainer == "score_distillation":
        trainer = ScoreDistillationTrainer(config)

    trainer.train()

    wandb.finish()


if __name__ == "__main__":
    main()
