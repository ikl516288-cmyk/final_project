"""Stage-wise training and checkpoint handling."""

import math
import os
import tempfile
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from models import DDPCFMD
from models.radiance import RadianceReconstruction
from models.transmission import TransmissionEstimation
from .losses import PhysicallyConsistentReconstructionLoss
from val import image_psnr, image_ssim, read_rgb_target


# 训练模型中 卷积 BN linear 权重初始化
def initialize_training_weights(module): # 权重初始化；
    """Apply the research training initialization before loading checkpoints."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)): # 卷积 正态分布N（0，0.02*2 ） 看情况偏置
        nn.init.normal_(module.weight, 0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

    if isinstance(module, nn.BatchNorm2d): # 态分布N（1，0.02*2 ） 看情况偏置
        nn.init.normal_(module.weight, 1, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

    if isinstance(module, nn.Linear): # Xavier uniform，bias 置零
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# 根据输入的stage创建模型，然后初始化里面的模块参数 -- 里面的joint的时候会用之前两个阶段训练好的参数？实现训练和微调？？
def build_training_model(stage, image_size, device="cpu"): # 按 stage 选模型类
    architectures = {
        "transmission": TransmissionEstimation,
        "radiance": RadianceReconstruction,
        "joint": DDPCFMD,
    }
    model = architectures[stage](image_size=image_size).to(device)
    model.apply(initialize_training_weights)
    return model


# 学习率策略选择 -- branch_decay  //  constant
def learning_rate_multiplier(epoch, schedule):
    if schedule == "branch_decay": # epoch ≤ 300 时返回 1（学习率不变）；epoch > 300 时返回 -epoch/200 + 2.5
        # MultiplicativeLR applies this factor to the current learning rate.
        return -epoch / 200 + 2.5 if epoch > 300 else 1
    if schedule == "constant":
        return 1
    raise ValueError(f"Unknown learning-rate schedule: {schedule}")


# 进行预测和返回预测值字典
def training_predictions(model, stage, sample):
    """Route stage inputs and return predictions by physical quantity."""
    if stage == "transmission":
        airlight_dop, transmission_dop, tgi_transmission, transmission = model(
            sample["vlp"],
            sample["intensity"],
            sample["polarization_difference"],
            sample["tgi"],
        )
        return dict(
            airlight_dop=airlight_dop,
            transmission_dop=transmission_dop,
            transmission=transmission,
            tgi_transmission=tgi_transmission,
        )
    if stage == "radiance":
        airlight, radiance = model(
            sample["vlp"], sample["intensity"], sample["transmission"], sample["lwir"]
        )
        return dict(airlight=airlight, radiance=radiance)
    return model(
        sample["vlp"],
        sample["intensity"],
        sample["polarization_difference"],
        sample["lwir"],
        sample["tgi"],
    )._asdict()


# 这里检查的是training-checkpoint格式，不是纯权重。如果你只有纯权重 .pth，这个函数不适用，需要自己 load_state_dict
def load_training_checkpoint(path, expected_stage, image_size):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != "ddpcfmd-training-v1": # format 必须是 "ddpcfmd-training-v1"
        raise ValueError("Use a checkpoint created by this public training code.")
    if state.get("stage") != expected_stage:
        raise ValueError("Checkpoint stage does not match the requested model.")
    if tuple(state.get("image_size", ())) != tuple(image_size):
        print(
            f"Checkpoint input size {state.get('image_size')} -> {list(image_size)}. "
            "Model weights will be checked strictly."
        )
    return state


# joint的时候看是否有前两个阶段的参数路径，有的话模型的这两个网络层的权重矩阵加载
def initialize_joint_training(
    model, image_size, transmission_path=None, radiance_path=None
):
    for stage, path, branch in (
        ("transmission", transmission_path, model.transmission_estimation),
        ("radiance", radiance_path, model.radiance_reconstruction),
    ):
        if path is not None:
            state = load_training_checkpoint(path, stage, image_size)
            branch.load_state_dict(state["model"], strict=True)



class DDPCFMDTrainer:
    """Optimize one training stage and save its latest checkpoint."""

    def __init__(
        self, model, stage, data_loader, config, device, output_dir, resume=None,
        amp=False, validation_loader=None, initial_best=None,
    ):
        check_training_config(config, stage)
        self.device = torch.device(device)
        self.model = model.to(self.device)
        if amp and self.device.type != "cuda":
            raise ValueError("AMP training requires a CUDA device.")
        self.amp = amp
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp)
        self.stage = stage
        self.data_loader = data_loader
        self.validation_loader = validation_loader
        self.config = config
        self.loss = PhysicallyConsistentReconstructionLoss(stage, config["loss_weights"])
        self.optimizer = torch.optim.Adam(self.model.parameters(), **config["optimizer"])

        # ------------- change1 原先的学习率方法MultiplicativeLR是每次相乘 LambdaLR才是使用返回值作为每次更新的学习率 ---------
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=partial(learning_rate_multiplier,schedule=config["lr_schedule"])
        )
        # self.lr_scheduler = torch.optim.lr_scheduler.MultiplicativeLR(
        #     self.optimizer,
        #     lr_lambda=partial(learning_rate_multiplier, schedule=config["lr_schedule"]),
        # )
        self.training_options = {
            "optimizer": config["optimizer"],
            "loss_weights": config["loss_weights"],
            "lr_schedule": config["lr_schedule"],
        }
        self.output_dir = Path(output_dir)
        self.checkpoint_path = self.output_dir / f"{stage}-last.pth"
        self.best_validation = {
            "psnr": None,
            "psnr_epoch": None,
            "ssim": None,
            "ssim_epoch": None,
            "checkpoint_epoch": None,
        }
        if initial_best is not None:
            self.best_validation.update(initial_best)
        self.resumed_state = None
        self.start_epoch = 1
        if self.checkpoint_path.exists() and (
            resume is None or Path(resume).resolve() != self.checkpoint_path.resolve()
        ):
            raise FileExistsError(
                "A training checkpoint already exists here; use --resume or a new output directory."
            )
        if resume is not None:
            self.resume_training(resume)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.best_validation["checkpoint_epoch"] is not None and self.resumed_state:
            best_path = self.best_checkpoint_path(self.best_validation["checkpoint_epoch"])
            if not best_path.exists():
                self.resumed_state["best_validation"] = self.best_validation.copy()
                self._write_checkpoint(best_path, self.resumed_state)

    def best_checkpoint_path(self, epoch):
        return self.output_dir / f"{self.stage}-epoch_{epoch:03d}_best.pth"

    @staticmethod
    def _write_checkpoint(path, state):
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix="checkpoint-", suffix=".tmp"
        )
        os.close(descriptor)
        try:
            torch.save(state, temporary)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def resume_training(self, path):
        state = load_training_checkpoint(path, self.stage, self.config["image_size"])
        if state["training_options"] != self.training_options:
            raise ValueError(
                "Resume with the saved optimizer/loss/scheduler settings; epochs may be increased."
            )
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        if self.amp and state.get("grad_scaler"):
            self.scaler.load_state_dict(state["grad_scaler"])
        self.resumed_state = state
        saved_best = state.get("best_validation")
        if isinstance(saved_best, dict):
            self.best_validation.update(saved_best)
        self.start_epoch = state["epoch"] + 1
        if self.start_epoch > self.config["epochs"]:
            raise ValueError(
                "The checkpoint has already reached the configured total epochs."
            )

    def train_epoch(self, epoch):
        self.model.train()
        loss_sum, sample_count = 0.0, 0
        for sample in self.data_loader:
            sample = {
                name: value.to(self.device) if isinstance(value, torch.Tensor) else value
                for name, value in sample.items()
            }
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                predictions = training_predictions(self.model, self.stage, sample)
            # Compute the reconstruction losses in FP32.
            predictions = {name: value.float() for name, value in predictions.items()}
            loss = self.loss(predictions, sample)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            batch_size = sample["vlp"].shape[0]
            loss_sum += loss.detach().item() * batch_size
            sample_count += batch_size
        if not sample_count:
            raise ValueError("No training samples were loaded.")
        self.lr_scheduler.step()
        return loss_sum / sample_count

    def validate(self):
        if self.validation_loader is None:
            return None
        target_field = "transmission" if self.stage == "transmission" else "radiance"
        target_folder = "T" if self.stage == "transmission" else "R"
        previous_mode = self.model.training
        self.model.eval()
        psnr_values, ssim_values = [], []
        with torch.inference_mode():
            for sample in self.validation_loader:
                name = sample["name"][0]
                sample = {
                    key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                    for key, value in sample.items()
                }
                with torch.autocast(device_type=self.device.type, enabled=self.amp):
                    predictions = training_predictions(self.model, self.stage, sample)
                prediction = predictions[target_field][0].float().clamp(0, 1)
                target_path = (
                    self.validation_loader.dataset.data_root
                    / target_folder
                    / f"{name}.png"
                )
                target, original_size = read_rgb_target(target_path)
                prediction = F.interpolate(
                    prediction.unsqueeze(0), size=original_size, mode="bilinear",
                    align_corners=False,
                )[0].cpu()
                psnr_values.append(image_psnr(prediction, target))
                ssim_values.append(image_ssim(prediction, target))
        self.model.train(previous_mode)
        if not psnr_values:
            raise ValueError("No validation samples were loaded.")
        return {
            "psnr": sum(psnr_values) / len(psnr_values),
            "ssim": sum(ssim_values) / len(ssim_values),
        }

    def save_training_checkpoint(self, epoch, validation=None):
        improved_psnr = validation is not None and (
            self.best_validation["psnr"] is None
            or validation["psnr"] > self.best_validation["psnr"]
        )
        improved_ssim = validation is not None and (
            self.best_validation["ssim"] is None
            or validation["ssim"] > self.best_validation["ssim"]
        )
        if improved_psnr:
            self.best_validation["psnr"] = validation["psnr"]
            self.best_validation["psnr_epoch"] = epoch
            self.best_validation["checkpoint_epoch"] = epoch
        if improved_ssim:
            self.best_validation["ssim"] = validation["ssim"]
            self.best_validation["ssim_epoch"] = epoch
        state = {
            "format": "ddpcfmd-training-v1",
            "stage": self.stage,
            "image_size": list(self.config["image_size"]),
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "training_options": self.training_options,
            "grad_scaler": self.scaler.state_dict(),
            "best_validation": self.best_validation.copy(),
        }
        self._write_checkpoint(self.checkpoint_path, state)
        if improved_psnr:
            best_path = self.best_checkpoint_path(epoch)
            self._write_checkpoint(best_path, state)
            for old_path in self.output_dir.glob(f"{self.stage}-epoch_*_best.pth"):
                if old_path != best_path:
                    old_path.unlink()

    def train(self):
        final_loss = None
        for epoch in range(self.start_epoch, self.config["epochs"] + 1):
            final_loss = self.train_epoch(epoch)
            if epoch % self.config["save_every"] == 0 or epoch == self.config["epochs"]:
                validation = self.validate()
                self.save_training_checkpoint(epoch, validation)
                message = (
                    f"{self.stage} | epoch {epoch}/{self.config['epochs']} | "
                    f"training loss {final_loss:.6f}"
                )
                if validation is not None:
                    message += (
                        f" | validation PSNR {validation['psnr']:.4f} dB"
                        f" | SSIM {validation['ssim']:.6f}"
                        f" | best PSNR {self.best_validation['psnr']:.4f} dB"
                        f" (epoch {self.best_validation['psnr_epoch']})"
                        f" | best SSIM {self.best_validation['ssim']:.6f}"
                        f" (epoch {self.best_validation['ssim_epoch']})"
                    )
                print(message)
            else:
                print(
                    f"{self.stage} | epoch {epoch}/{self.config['epochs']} | "
                    f"training loss {final_loss:.6f}"
                )
        return final_loss


def check_training_config(config, stage=None):
    required = {
        "stage",
        "image_size",
        "batch_size",
        "epochs",
        "num_workers",
        "shuffle",
        "optimizer",
        "lr_schedule",
        "loss_weights",
        "save_every",
    }
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError(
            "Use the fields in configs/<stage>.json; unknown or missing fields are not accepted."
        )
    if config["stage"] not in ("transmission", "radiance", "joint"):
        raise ValueError("Unknown training stage in configuration.")
    if stage is not None and config["stage"] != stage:
        raise ValueError("Configuration stage does not match --stage.")
    if type(config["shuffle"]) is not bool:
        raise ValueError("shuffle must be a boolean.")
    size = config["image_size"]
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(x) is not int or x < 80 or x % 8 for x in size)
    ):
        raise ValueError("image_size must contain two multiples of 8, each at least 80.")
    for name in ("batch_size", "epochs", "save_every", "num_workers"):
        minimum = 0 if name == "num_workers" else 1
        if type(config[name]) is not int or config[name] < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if learning_rate_multiplier(config["epochs"], config["lr_schedule"]) <= 0:
        raise ValueError(
            "branch_decay requires epochs < 500; choose constant for longer runs."
        )
    optimizer = config["optimizer"]
    if not isinstance(optimizer, dict) or set(optimizer) != {
        "lr",
        "betas",
        "weight_decay",
        "amsgrad",
    }:
        raise ValueError("Specify optimizer lr, betas, weight_decay and amsgrad.")
    for name, value, strictly_positive in (
        ("lr", optimizer["lr"], True),
        ("weight_decay", optimizer["weight_decay"], False),
    ):
        if (
            type(value) not in (float, int)
            or not math.isfinite(value)
            or value < 0
            or (strictly_positive and value == 0)
        ):
            raise ValueError(f"Invalid {name}.")
    betas = optimizer["betas"]
    if (
        not isinstance(betas, list)
        or len(betas) != 2
        or any(type(x) not in (int, float) or not 0 <= x < 1 for x in betas)
    ):
        raise ValueError("Adam betas must contain two values in [0, 1).")
    if type(optimizer["amsgrad"]) is not bool or not isinstance(
        config["loss_weights"], dict
    ):
        raise ValueError("Invalid amsgrad or loss_weights value.")
    PhysicallyConsistentReconstructionLoss(config["stage"], config["loss_weights"])
