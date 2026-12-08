"""Dual-Driven Physically Consistent Fusion for Multimodal Dehazing."""

from typing import NamedTuple

from torch import Tensor, nn

from .radiance import RadianceReconstruction
from .transmission import TransmissionEstimation


# 输出容器 定义了推导过程中6个中间量 AP TP T_VIS T_a A_0 R_VIS(R)
# 根据公式 是I_pa用数据驱动推出 AP TP A_0   I_a用数据推出T_a 融合推理出T_VIS    用I_po,I_pa推出R_vis  前面一起推出R
class DDPCFMDOutput(NamedTuple):  # NamedTuple - 带字段名的元组 -- 可以按照名字和顺序查询、不可更改
    """Polarization, transmission, airlight, and radiance estimates."""

    airlight_dop: Tensor
    transmission_dop: Tensor
    transmission: Tensor
    tgi_transmission: Tensor   

    airlight: Tensor
    radiance: Tensor


class DDPCFMD(nn.Module):
    """Multimodal dehazing with aligned floating-point NCHW inputs.

    5个输入 —— 3个RGB偏振视角、总可见光强度I、I*IP、长波红外、时间门控
    
    Input channels: VLP 9, intensity 3, polarization difference 3, LWIR 1, TGI 1.
    Values use the [0, 1] scale. Each spatial dimension must be at least 80
    and divisible by 8; image_size is fixed at construction.
    """

    #------------------ 初始化和输入尺寸验证  -------------------
    def __init__(self, image_size=(240, 320)):   
        super().__init__()
        if (
            not isinstance(image_size, (tuple, list))  # 规定了输入的图片尺寸 image_size 的类型是 元组或者列表
            or len(image_size) != 2 # 规定 image_size 有两个元素
            # 后面涉及3次下采样-即size要÷8  ，  并且后面swinT的窗口是10所以要求下采样结束后的最深特征图不小于一个窗口
            or any(type(size) is not int or size < 80 or size % 8 for size in image_size) # 规定 image_size 的两个尺寸--是int类型 大于80能被8整除
        ):
            raise ValueError("image_size must contain two multiples of 8, each at least 80.")
        self.image_size = tuple(image_size)  # 输入尺寸转为元组

        # 在这里初始化构造的时候就规定了image_size，不能动态接收不同尺寸的图像

        # stage1 涉及到由I_pa经N1推AP、TP和物理推IP 最后得到T_pa，由I_a经N4推T_a，最后加上I_pa一起三者推出T_VIS
        self.transmission_estimation = TransmissionEstimation(self.image_size)
        # stage2 涉及到由I_pa经N2推A0，后由I_pa\T_pa\A0一起推出R_pa,由I_po推出R_pa,最后R、I_pa、T_VIS一起推出R
        self.radiance_reconstruction = RadianceReconstruction(self.image_size)



    #---------------------  输入验证  ------------------------------
    # 在forward一开始就调用，逐个验证5个输入
    def validate_modalities(self, vlp, intensity, polarization_difference, lwir, tgi):
        """Check input shapes, batch size, device, and dtype."""
        inputs = (  # 每个元组 （名字， 张量/变量， 期望通道数），3是RGB，1是灰度，9是三个角度
            ("vlp", vlp, 9),
            ("intensity", intensity, 3),
            ("polarization_difference", polarization_difference, 3),
            ("lwir", lwir, 1),
            ("tgi", tgi, 1),
        )
        for name, tensor, channels in inputs:
            if not isinstance(tensor, Tensor) or tensor.ndim != 4: # 必须是张量类型、四维度的NCHW
                raise ValueError(f"{name} must be a four-dimensional NCHW tensor.")
            
            if tensor.shape[1] != channels or tuple(tensor.shape[2:]) != self.image_size:
                raise ValueError(
                    f"{name} must have {channels} channels and spatial size {self.image_size}."
                )
            
            if not tensor.is_floating_point() or tensor.shape[0] < 1:  # 是浮点类型的方便计算 并且批次Batch不为空
                raise ValueError(f"{name} must be floating point with a nonempty batch.")
            
            if (
                tensor.shape[0] != vlp.shape[0]
                or tensor.device != vlp.device
                or tensor.dtype != vlp.dtype
            ): # 以vlp为基准，所有的模态的batch、device、dtype都要一样 
               # 后续要 torch.cat 拼接特征，device/dtype 不一致会报错
                raise ValueError("All modalities must share batch size, device and dtype.")


    def forward(self, vlp, intensity, polarization_difference, lwir, tgi):
        # 对输入的5个参数进行输入验证
        self.validate_modalities(vlp, intensity, polarization_difference, lwir, tgi)
        # stage1 透射估计  结果分别是AP TP T_a T_VIS，通过输入的I_pa\I\I*IP\时间门控
        airlight_dop, transmission_dop, tgi_transmission, transmission = (
            self.transmission_estimation(vlp, intensity, polarization_difference, tgi)
        )
        # stage2 辐射重建 结果是A0、R，  通过输入I_pa\I\T_VIS\I_po
        airlight, radiance = self.radiance_reconstruction(vlp, intensity, transmission, lwir)
        return DDPCFMDOutput(# 最后返回6个中间值和结果
            airlight_dop, transmission_dop, transmission, tgi_transmission, airlight, radiance
        )
