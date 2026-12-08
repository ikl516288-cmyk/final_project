"""Multimodal training samples in NPY/PNG format."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset


# 每个阶段需要哪些字段
STAGE_FIELDS = {
    "transmission": ( # stage1
        "vlp",
        "intensity",
        "polarization_difference",
        "airlight_dop",
        "transmission_dop",
        "transmission",
        "tgi",
    ),
    "radiance": ( # stage2
        "vlp", "intensity", "transmission", "airlight", "radiance", "lwir"),

    "joint": ( # stage3 联合训练
        "vlp",
        "intensity",
        "polarization_difference",
        "airlight_dop",
        "transmission_dop",
        "transmission",
        "tgi",
        "airlight",
        "radiance",
        "lwir",
    ),
}

# Map physical quantities to the NPY/PNG dataset folders.
FIELD_FILES = { # 字段到磁盘文件的映射
    "vlp": ("I_alpha", ".npy", 9),
    "intensity": ("I_hat", ".png", 3),
    "polarization_difference": ("delta_I_hat", ".png", 3),

    # 把 (3,) 变成 (3,1,1)，再 expand 成 (3,H,W)。这对应论文假设“AP 跨通道空间均匀”，整个图像每个位置共用同一个三通道向量
    "airlight_dop": ("P_A", ".npy", 3),  # 通道数是 3，但文件是 .npy，且内容不是 H×W×3 图像，而是三元素向量

    "transmission_dop": ("P_T", ".png", 3),
    "transmission": ("T", ".png", 3),
    "tgi": ("gated", ".png", 1),
    "airlight": ("A_infinity", ".png", 3),
    "radiance": ("R", ".png", 3),
    "lwir": ("ir_foggy", ".png", 1),
}


class MultimodalTrainingDataset(Dataset):
    """Load stage-specific training fields and resize them with bilinear interpolation."""

    def __init__(self, data_root, stage, image_size=(240, 320)):

        if stage not in STAGE_FIELDS: # 校验 stage；
            raise ValueError(f"Unknown training stage: {stage}")
        
        self.data_root = Path(data_root)
        self.stage = stage
        self.image_size = tuple(image_size)
        self.fields = STAGE_FIELDS[stage] # 该阶段所需要的字段名列表
        for field in self.fields:
            folder = self.data_root / FIELD_FILES[field][0]
            if not folder.is_dir(): # 检查该阶段需要的每个字段文件夹I_alpha、I_hat共10个等是否存在
                raise FileNotFoundError(f"Missing training directory for {field}: {folder}")
            
        self.sample_names = sorted(path.stem for path in (self.data_root / "I_alpha").glob("*.npy"))
        if not self.sample_names: # 用 I_alpha/*.npy 的文件名作为样本名列表，排序保证可复现
            raise ValueError("The I_alpha directory contains no training samples.")

    def __len__(self):
        return len(self.sample_names)

    def load_training_field(self, field, sample_name): # 单个字段加载
        folder, extension, channels = FIELD_FILES[field] # eg： "I_alpha", ".npy", 9
        path = self.data_root / folder / (sample_name + extension)

        if extension == ".npy":
            array = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
            if field == "airlight_dop":
                if array.shape != (3,): # (3,)
                    raise ValueError(f"{path} must contain a three-element airlight DoP vector.")
                tensor = torch.from_numpy(array.copy())[:, None, None] # (3,1,1)
                tensor = tensor.expand(-1, *self.image_size).contiguous() # (3,H，W)
            else: # vlp
                if array.ndim != 3 or array.shape[-1] != channels: # 要求 H×W×C
                    raise ValueError(f"{path} must have H x W x {channels} layout.")
                tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))) # 变成（C，H，W）并且要求连续

        else: # 如果是.png文件
            with Image.open(path) as image:
                array = ( # 1 通道用 "L" 模式，3 通道用 "RGB"
                    np.array(image.convert("L" if channels == 1 else "RGB"), dtype=np.float32)
                    / 255.0 # 除以 255 归一化到 [0,1]
                )
            array = array[None, ...] if channels == 1 else array.transpose(2, 0, 1) # 1 通道加 [None,...] → (1,H,W) 3通道转为（3，W，H）
            tensor = torch.from_numpy(np.ascontiguousarray(array))

        if not torch.isfinite(tensor).all(): # 有限性检查 防止 NaN/Inf 进入训练。
            raise ValueError(f"Non-finite values in training sample: {path}")
        
        if tuple(tensor.shape[1:]) != self.image_size: # 如果尺寸不匹配，双线性插值 resize
            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=self.image_size,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
        return tensor

    def __getitem__(self, index):
        sample_name = self.sample_names[index]
        return {
            **{field: self.load_training_field(field, sample_name) for field in self.fields},
            "name": sample_name,
        }
