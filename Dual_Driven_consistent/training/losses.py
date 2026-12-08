"""Weighted L1/L2 supervision for physical predictions."""

import math

from torch import nn
from torch.nn import functional as F

STAGE_TARGETS = { # 预测与目标的对应
    "transmission": {
        "airlight_dop": "airlight_dop",
        "transmission_dop": "transmission_dop",
        "transmission": "transmission",
        "tgi_transmission": "transmission",  # TGI 透射参考 Ta 也用Tvis作为监督目标
    },
    "radiance": {"airlight": "airlight", "radiance": "radiance"},
}
STAGE_TARGETS["joint"] = {**STAGE_TARGETS["transmission"], **STAGE_TARGETS["radiance"]}


class PhysicallyConsistentReconstructionLoss(nn.Module):
    """Weighted L1/L2 loss for each predicted physical quantity.

    Each weights entry is an [L1, L2] pair. Both transmission predictions
    share the transmitted-light target.
    """

    def __init__(self, stage, weights):
        super().__init__()

        if stage not in STAGE_TARGETS:
            raise ValueError(f"Unknown training stage: {stage}")
        
        self.targets = STAGE_TARGETS[stage] # weights字典 里的键不能超出 joint 的所有预测字段
        unknown = set(weights) - set(STAGE_TARGETS["joint"])
        if unknown:
            raise ValueError(f"Unknown reconstruction-loss terms: {sorted(unknown)}")
        
        self.weights = {}
        for prediction in self.targets: # # 只遍历当前阶段需要的字段 eg： "airlight_dop": [2.0, 1.0],
            pair = weights.get(prediction) # pair = 【2.0，1.0】
            if (
                not isinstance(pair, (list, tuple))  # 必须是 list 或 tuple
                or len(pair) != 2  # 长度必须为 2（通常对应 L1 损失权重和 L2 损失权重，或者两种不同物理约束的权重）
                or any( # 必须是int或者float，有限，非负
                    type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    for value in pair
                )
                or sum(pair) <= 0 # 两个权重不能同时为0
            ):
                raise ValueError(
                    f"Specify nonnegative [L1, L2] weights with a positive sum for {prediction}."
                )
            self.weights[prediction] = tuple(float(value) for value in pair) # weights【airlight_dop】 = （2.0，1.0）

    def forward(self, predictions, sample):
        terms = []
        for prediction, target in self.targets.items():
            estimate, reference = predictions[prediction], sample[target]
            if estimate.shape != reference.shape:
                raise ValueError(f"Prediction/target shape mismatch for {prediction}.")
            l1_weight, l2_weight = self.weights[prediction]
            terms.append(l1_weight * F.l1_loss(estimate, reference))
            terms.append(l2_weight * F.mse_loss(estimate, reference))
        return sum(terms)
