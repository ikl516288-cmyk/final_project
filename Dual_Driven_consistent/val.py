"""Run validation inference and report PSNR and SSIM for DDPCFMD checkpoints."""

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models import DDPCFMD
from models.radiance import RadianceReconstruction
from models.transmission import TransmissionEstimation
from training.data import MultimodalTrainingDataset


def load_model_state(path, expected_stage, model, image_size):
    """Load a public training checkpoint or a plain model state dictionary."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid checkpoint: {path}")

    if state.get("format") == "ddpcfmd-training-v1":
        if state.get("stage") != expected_stage:
            raise ValueError(
                f"Checkpoint {path} is for stage {state.get('stage')!r}, "
                f"expected {expected_stage!r}."
            )
        weights = state.get("model")
        saved_size = state.get("image_size")
        if saved_size is not None and tuple(saved_size) != tuple(image_size):
            print(
                f"Checkpoint input size {saved_size} -> {list(image_size)}. "
                "Model weights will be checked strictly."
            )
    else:
        weights = state

    if not isinstance(weights, dict):
        raise ValueError(f"Checkpoint {path} does not contain model weights.")
    model.load_state_dict(weights, strict=True)
    return state.get("epoch") if state.get("format") == "ddpcfmd-training-v1" else None


def make_model(args, device):
    if args.task == "transmission":
        if not args.checkpoint:
            raise ValueError("--task transmission requires --checkpoint.")
        model = TransmissionEstimation(image_size=args.image_size).to(device)
        epoch = load_model_state(args.checkpoint, "transmission", model, args.image_size)
        return model.eval(), "transmission", epoch

    if args.task == "radiance":
        if not args.checkpoint:
            raise ValueError("--task radiance requires --checkpoint.")
        model = RadianceReconstruction(image_size=args.image_size).to(device)
        epoch = load_model_state(args.checkpoint, "radiance", model, args.image_size)
        return model.eval(), "radiance", epoch

    if args.checkpoint:
        model = DDPCFMD(image_size=args.image_size).to(device)
        epoch = load_model_state(args.checkpoint, "joint", model, args.image_size)
        return model.eval(), "joint", epoch

    if not args.transmission_checkpoint or not args.radiance_checkpoint:
        raise ValueError(
            "Dehazing requires a joint --checkpoint, or both "
            "--transmission_checkpoint and --radiance_checkpoint."
        )
    model = DDPCFMD(image_size=args.image_size).to(device)
    transmission_epoch = load_model_state(
        args.transmission_checkpoint, "transmission", model.transmission_estimation,
        args.image_size,
    )
    radiance_epoch = load_model_state(
        args.radiance_checkpoint, "radiance", model.radiance_reconstruction,
        args.image_size,
    )
    return model.eval(), "transmission+radiance", (transmission_epoch, radiance_epoch)


def read_rgb_target(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        values = torch.tensor(bytearray(image.tobytes()), dtype=torch.uint8)
        tensor = values.view(height, width, 3).permute(2, 0, 1).float().div_(255.0)
    return tensor, (height, width)


def save_rgb_image(tensor, path):
    image = tensor.detach().clamp(0, 1).mul(255).round().byte()
    array = image.permute(1, 2, 0).cpu().contiguous().numpy()
    Image.fromarray(array, mode="RGB").save(path)


def image_psnr(prediction, target):
    mse = F.mse_loss(prediction, target).item()
    return math.inf if mse == 0 else -10.0 * math.log10(mse)


def image_ssim(prediction, target, window_size=11, sigma=1.5):
    """Compute RGB SSIM with a Gaussian window and data range 1."""
    channels, height, width = prediction.shape
    size = min(window_size, height if height % 2 else height - 1,
               width if width % 2 else width - 1)
    if size < 1:
        raise ValueError("Images are too small to compute SSIM.")
    coordinates = torch.arange(size, device=prediction.device, dtype=prediction.dtype)
    coordinates = coordinates - (size - 1) / 2
    gaussian = torch.exp(-(coordinates ** 2) / (2 * sigma ** 2))
    gaussian = gaussian / gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :]).expand(channels, 1, size, size)

    x, y = prediction.unsqueeze(0), target.unsqueeze(0)
    mean_x = F.conv2d(x, kernel, groups=channels)
    mean_y = F.conv2d(y, kernel, groups=channels)
    mean_x_sq, mean_y_sq, mean_xy = mean_x.square(), mean_y.square(), mean_x * mean_y
    var_x = F.conv2d(x.square(), kernel, groups=channels) - mean_x_sq
    var_y = F.conv2d(y.square(), kernel, groups=channels) - mean_y_sq
    cov_xy = F.conv2d(x * y, kernel, groups=channels) - mean_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * mean_xy + c1) * (2 * cov_xy + c2)) / (
        (mean_x_sq + mean_y_sq + c1) * (var_x + var_y + c2)
    )
    return score.mean().item()


def predict(model, task, sample):
    if task == "transmission":
        return model(
            sample["vlp"], sample["intensity"],
            sample["polarization_difference"], sample["tgi"],
        )[3]
    if task == "radiance":
        return model(
            sample["vlp"], sample["intensity"], sample["transmission"], sample["lwir"]
        )[1]
    return model(
        sample["vlp"], sample["intensity"], sample["polarization_difference"],
        sample["lwir"], sample["tgi"],
    ).radiance


def main():
    parser = argparse.ArgumentParser(
        description="Run DDPCFMD validation inference and calculate PSNR/SSIM."
    )
    parser.add_argument("--task", choices=("transmission", "radiance", "dehaze"),
                        required=True)
    parser.add_argument("--data_root", type=Path, required=True,
                        help="Validation dataset root with the training directory layout.")
    parser.add_argument("--checkpoint", type=Path,
                        help="Single-stage checkpoint, or a joint checkpoint for dehazing.")
    parser.add_argument("--transmission_checkpoint", type=Path,
                        help="Transmission checkpoint used with --task dehaze.")
    parser.add_argument("--radiance_checkpoint", type=Path,
                        help="Radiance checkpoint used with --task dehaze.")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/validation"))
    parser.add_argument("--image_size", type=int, nargs=2, default=(240, 320),
                        metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true",
                        help="Use CUDA autocast during inference.")
    args = parser.parse_args()

    if args.image_size[0] < 80 or args.image_size[1] < 80 or any(
        size % 8 for size in args.image_size
    ):
        parser.error("--image_size values must be multiples of 8 and at least 80.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu.")
    if args.amp and device.type != "cuda":
        parser.error("--amp requires a CUDA device.")

    try:
        model, checkpoint_stage, epoch = make_model(args, device)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    dataset_stage = "joint" if args.task == "dehaze" else args.task
    dataset = MultimodalTrainingDataset(args.data_root, dataset_stage, args.image_size)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    target_folder = "T" if args.task == "transmission" else "R"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []

    with torch.inference_mode():
        for sample in loader:
            name = sample["name"][0]
            sample = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in sample.items()
            }
            with torch.autocast(device_type=device.type, enabled=args.amp):
                prediction = predict(model, args.task, sample)[0].float().clamp(0, 1)

            target_path = args.data_root / target_folder / f"{name}.png"
            target_original, original_size = read_rgb_target(target_path)
            prediction_original = F.interpolate(
                prediction.unsqueeze(0), size=original_size, mode="bilinear",
                align_corners=False,
            )[0].cpu()
            psnr = image_psnr(prediction_original, target_original)
            ssim = image_ssim(prediction_original, target_original)
            save_rgb_image(prediction_original, args.output_dir / f"{name}.png")
            metric_rows.append((name, psnr, ssim))
            print(f"{name}: PSNR {psnr:.4f} dB | SSIM {ssim:.6f}")

    mean_psnr = sum(row[1] for row in metric_rows) / len(metric_rows)
    mean_ssim = sum(row[2] for row in metric_rows) / len(metric_rows)
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample", "psnr_db", "ssim"))
        writer.writerows(metric_rows)
        writer.writerow(("MEAN", mean_psnr, mean_ssim))

    summary = {
        "task": args.task,
        "checkpoint_stage": checkpoint_stage,
        "checkpoint_epoch": epoch,
        "image_size": list(args.image_size),
        "metric_resolution": "original target image size",
        "sample_count": len(metric_rows),
        "mean_psnr_db": mean_psnr if math.isfinite(mean_psnr) else "Infinity",
        "mean_ssim": mean_ssim,
        "amp": args.amp,
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Mean: PSNR {mean_psnr:.4f} dB | SSIM {mean_ssim:.6f}")
    print(f"Saved predictions and metrics to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
