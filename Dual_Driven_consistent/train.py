"""DDPCFMD training entry point."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training.data import MultimodalTrainingDataset
from training.engine import (
    DDPCFMDTrainer,
    build_training_model,
    check_training_config,
    initialize_joint_training,
)


def train_ddpcfmd():
    parser = argparse.ArgumentParser(description="DDPCFMD training")
    parser.add_argument(
        "--stage", choices=("transmission", "radiance", "joint"), required=True
    )
    parser.add_argument(
        "--data_root", type=Path, required=True, help="Prepared training samples only."
    )
    parser.add_argument(
        "--val_data_root", type=Path, required=True,
        help="Prepared validation samples with the same directory layout.",
    )
    parser.add_argument("--config", type=Path, help="Defaults to configs/<stage>.json.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--resume", type=Path, help="Continue a checkpoint from this public training code."
    )
    parser.add_argument(
        "--transmission_weights",
        type=Path,
        help="Initialize the joint model's transmission branch.",
    )
    parser.add_argument(
        "--radiance_weights",
        type=Path,
        help="Initialize the joint model's radiance branch.",
    )
    parser.add_argument(
        "--amp", action="store_true", help="Enable CUDA mixed-precision training."
    )
    parser.add_argument("--best_psnr", type=float,
                        help="Seed best validation PSNR when resuming an older checkpoint.")
    parser.add_argument("--best_ssim", type=float,
                        help="SSIM recorded with --best_psnr when resuming an older checkpoint.")
    parser.add_argument("--best_epoch", type=int,
                        help="Epoch associated with the seeded best metrics.")
    args = parser.parse_args()
    if (args.transmission_weights or args.radiance_weights) and (
        args.stage != "joint" or args.resume
    ):
        parser.error("Stage initialization weights are for a new joint run only.")
    config_path = args.config or Path(__file__).parent / "configs" / f"{args.stage}.json"
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    check_training_config(config, args.stage)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu.")
    if args.amp and device.type != "cuda":
        parser.error("--amp requires a CUDA device.")
    best_values = (args.best_psnr, args.best_ssim, args.best_epoch)
    if any(value is not None for value in best_values) and not all(
        value is not None for value in best_values
    ):
        parser.error("Specify --best_psnr, --best_ssim and --best_epoch together.")
    if args.best_epoch is not None and (not args.resume or args.best_epoch < 1):
        parser.error("Seed best metrics only when resuming, with a positive epoch.")
    dataset = MultimodalTrainingDataset(args.data_root, args.stage, config["image_size"])
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=config["shuffle"],
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
    )
    validation_dataset = MultimodalTrainingDataset(
        args.val_data_root, args.stage, config["image_size"]
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = build_training_model(args.stage, config["image_size"], device)
    if args.stage == "joint":
        initialize_joint_training(
            model, config["image_size"], args.transmission_weights, args.radiance_weights
        )
    initial_best = None
    if args.best_epoch is not None:
        initial_best = {
            "psnr": args.best_psnr,
            "psnr_epoch": args.best_epoch,
            "ssim": args.best_ssim,
            "ssim_epoch": args.best_epoch,
            "checkpoint_epoch": args.best_epoch,
        }
    trainer = DDPCFMDTrainer(
        model,
        args.stage,
        loader,
        config,
        device,
        args.output_dir,
        args.resume,
        amp=args.amp,
        validation_loader=validation_loader,
        initial_best=initial_best,
    )
    trainer.train()


if __name__ == "__main__":
    train_ddpcfmd()
