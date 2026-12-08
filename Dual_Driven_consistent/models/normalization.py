"""Spatial normalization layers."""

import functools
from torch import nn



# InstanceNorm2d -- 每个样本、每个通道，在 H×W 上单独归一化 || 不依赖batch，单张图也能算
#                   默认 affine=False，没有 weight/bias || 适用于风格迁移、图像生成、batch 小或不固定的任务	

# BatchNorm2d -- 每个通道，在 N×H×W 上跨样本归一化 || 依赖 batch，batch 小的时候统计量不稳
#                默认 affine=True，有 weight/bias || 适用于分类、检测等 batch 较大的任务
def spatial_normalization(norm_type="instance"):
    """Select instance or batch normalization."""
    if norm_type == "instance":
        return functools.partial(nn.InstanceNorm2d)
    if norm_type == "batch":
        return nn.BatchNorm2d
    raise ValueError(f"Unsupported spatial normalization: {norm_type}")
