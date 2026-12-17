"""Transformer, sampling, fusion, and estimation layers for DDPCFMD."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint
from .normalization import spatial_normalization


# 用于 PatchEmbedding 里统一处理 image_size 和 patch_size，如果传入（W，H）原样返回，如果传入S，返回（S，S）
def spatial_pair(value):
    """Convert a scalar spatial size to a height-width pair."""
    return value if isinstance(value, (tuple, list)) else (value, value)


# 1*1conv使通道数改变 -> sigmod激活
class EH(nn.Sequential): # 继承的是组装的类 -- 把传入的多个子模块按顺序串联，前一个的输出自动作为后一个的输入
    """Estimation head: 1x1 projection followed by sigmoid."""

    #  Conv2d(1×1)：通道 in_channels → out_channels，H、W 不变  // 
    #  Sigmoid：逐元素激活，输出范围 (0, 1)，shape 不变（AP TP T都是非负且物理可行，Sigmoid 保证这一点）
    def __init__(self, in_channels, out_channels):
        # nn.Sequential 的 __init__ 接受任意数量的 nn.Module 作为位置参数，并按照传入顺序把它们注册为子模块
        super().__init__(nn.Conv2d(in_channels, out_channels, 1), nn.Sigmoid())


# 1×1 Conv → Norm → LeakyReLU → 3×3 Conv → Norm → LeakyReLU → 1×1 Conv → Norm → LeakyReLU 
# 1×1 降维整合 → 3×3 局部上下文 → 1×1 调整输出
class DFFM(nn.Sequential):
    """Deep Feature Fusion Mechanism with local convolutions."""

    def __init__(self, in_channels, out_channels, norm_type="instance", bias=True):
        norm = spatial_normalization(norm_type)
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 1, bias=bias),
            norm(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=bias),
            norm(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 1, bias=bias),
            norm(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )


# 对输入进行分块卷积和展开  Swin Transformer 的标准 patch embedding 输出的是(B, L, token_dim)，其中L= H/2 * W/2
class PatchEmbedding(nn.Module):

    def __init__(self, image_size=224, patch_size=4, in_chans=3, token_dim=96, norm_layer=None):
        super().__init__()
        image_size = spatial_pair(image_size)
        patch_size = spatial_pair(patch_size)
        patch_resolution = [image_size[0] // patch_size[0], image_size[1] // patch_size[1]]
        self.image_size = image_size
        self.patch_size = patch_size
        self.patch_resolution = patch_resolution
        self.num_patches = patch_resolution[0] * patch_resolution[1]
        self.in_chans = in_chans
        self.token_dim = token_dim
        # 卷积分块 把 (B, in_chans, H, W) 变成 (B, token_dim, H/p, W/p)
        self.proj = nn.Conv2d(in_chans, token_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(token_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, channels, H, W = x.shape
        # 卷积分块(B, in_chans, H, W) 变成 (B, token_dim, H/p, W/p) 展平变成（B, token_dim,L）交换位置变成(B, L, token_dim)
        x = self.proj(x).flatten(2).transpose(1, 2)
        if self.norm is not None: # 可选LN
            x = self.norm(x)
        return x


# 对输入标准化 计算mean和std并且返回
class RescaleLayerNorm(nn.Module):

    def __init__(self, dim, eps=1e-05, detach_grad=False):
        super(RescaleLayerNorm, self).__init__()
        self.eps = eps
        self.detach_grad = detach_grad
        self.weight = nn.Parameter(torch.ones((1, dim, 1, 1)))
        self.bias = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.meta1 = nn.Conv2d(1, dim, 1) # 是 1×1 卷积，把标量 std/mean 映射成 C 维向量
        self.meta2 = nn.Conv2d(1, dim, 1)
        nn.init.trunc_normal_(self.meta1.weight, std=0.02)
        nn.init.constant_(self.meta1.bias, 1)
        nn.init.trunc_normal_(self.meta2.weight, std=0.02)
        nn.init.constant_(self.meta2.bias, 0)

    def forward(self, input):
        mean = torch.mean(input, dim=(1, 2, 3), keepdim=True) # mean over (C, H, W)
        std = torch.sqrt((input - mean).pow(2).mean(dim=(1, 2, 3), keepdim=True) + self.eps)
        normalized_input = (input - mean) / std # 标准化

        # 这里是是否将mean和std加入到梯度计算中，如果不detach，在计算从L（out）对input的梯度的时候有直接路径和间接路径
        # 如果detach就是将mean和std作为普通的参数进行计算梯度而不考虑中间的函数关系
        if self.detach_grad:
            rescale, rebias = (self.meta1(std.detach()), self.meta2(mean.detach()))
        else:
            rescale, rebias = (self.meta1(std), self.meta2(mean))
        out = normalized_input * self.weight + self.bias # 可学习的仿射变换 weight、bias 形状 (1, C, 1, 1)，逐通道缩放和平移
        return (out, rescale, rebias)  # 这里除了out还返回了mean和std，为了后续对标准化out进行fdfm之后再变换回来


# 下采样过程，把 token 还原成 (B, H, W, C) 按奇偶行/列取四个子集 输出的是  (B, (H/2)(W/2), 2C) 
# -------代码用 0::2 / 1::2 实现“隔行隔列采样”，等价于把 2×2 邻域拆成四个子集，-----------------------
# ---再在通道维拼接，然后线性降维。空间尺寸减半，通道翻倍后降为 2 倍。这是 Swin 的 Patch Merging 变体---
class SPM(nn.Module):
    """Slice Patch Merging."""

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x):
        """Merge tokens shaped (B, H * W, C) from four spatial offsets."""
        H, W = self.input_resolution
        B, L, channels = x.shape # 之前的patch结果是（B，L，token_dim）
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."
        x = x.view(B, H, W, channels) # 把L拆开为 H W
        # 按奇偶行取四个子集
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1) # 通道拼接：(B, H/2, W/2, 4C)
        x = x.view(B, -1, 4 * channels) # 展平：(B, (H/2)(W/2), 4C)
        x = self.norm(x)
        x = self.reduction(x) # LayerNorm + Linear 降维：4C → 2C
        return x


# 上采样过程，把 上一阶段的（B，H，W，C）变成（B，H，W，C*2）然后patch分配2*2 变成（B，H*2，W*2，C/2）
# 在分配的时候有pixelshuffle和upsample两种 加权得到最后的out
class DGU(nn.Module):
    """Dual-sampling Gating Upsampling with pixel-shuffle and bilinear branches."""

    def __init__(self, input_resolution, in_channels, scale_factor):
        super(DGU, self).__init__()
        self.input_resolution = input_resolution
        self.factor = scale_factor

        if self.factor == 2:
            self.gate = nn.Conv2d(in_channels, 2, 3, 1, 1, bias=True)
            self.conv = nn.Conv2d(in_channels, in_channels // 2, 1, 1, 0, bias=False) #通道从C到C/2
            # 空间放大 2 倍，通道从 C 变 C/2； Pixel Shuffle 擅长恢复局部纹理细节。 最后是（B，H*2，W*2，C/2）
            self.up_p = nn.Sequential( # Conv1x1(C → 2C) → PReLU → PixelShuffle(2) → Conv1x1(C/2 → C/2)
                nn.Conv2d(in_channels, 2 * in_channels, 1, 1, 0, bias=False),
                nn.PReLU(),
                nn.PixelShuffle(scale_factor),
                nn.Conv2d(in_channels // 2, in_channels // 2, 1, stride=1, padding=0, bias=False),
            )
            # 空间放大 2 倍，通道从 C 变 C/2； 双线性插值保持全局结构连贯。 最后是（B，H*2，W*2，C/2）
            self.up_b = nn.Sequential( # Conv1x1(C → C) → PReLU → Upsample(bilinear, 2x) → Conv1x1(C → C/2)
                nn.Conv2d(in_channels, in_channels, 1, 1, 0),
                nn.PReLU(),
                nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, in_channels // 2, 1, stride=1, padding=0, bias=False),
            )
        # Output mode doubles spatial size and retains the channel width.
        elif self.factor == 4:
            self.gate = nn.Conv2d(in_channels, 2, 3, 1, 1, bias=True)
            self.conv = nn.Conv2d(in_channels // 2, in_channels, 1, 1, 0, bias=False) #通道从C/2到C
            self.up_p = nn.Sequential(
                nn.Conv2d(in_channels, 2 * in_channels, 1, 1, 0, bias=False),
                nn.PReLU(),
                nn.PixelShuffle(2),
                nn.Conv2d(in_channels // 2, in_channels // 2, 1, stride=1, padding=0, bias=False),
            )
            self.up_b = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 1, 1, 0),
                nn.PReLU(),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, in_channels // 2, 1, stride=1, padding=0, bias=False),
            )

    def forward(self, x):
        """Upsample tokens shaped (B, H * W, C)."""
        if type(self.input_resolution) == int:
            H = self.input_resolution
            W = self.input_resolution
        elif type(self.input_resolution) == tuple:
            H, W = self.input_resolution
        B, L, channels = x.shape
        x = x.view(B, H, W, channels)
        x = x.permute(0, 3, 1, 2)
        x_p = self.up_p(x) # （B，C/2，H*2，W*2）
        x_b = self.up_b(x) #（B，C/2，H*2，W*2）
        gates = self.gate(torch.cat((x_p, x_b), dim=1)) #拼接为（B，C，H*2，W*2）然后gate是3*3卷积，通道从C到2，就是后续权重

        # ------------ change1 DGU里gate加权的时候权重先softmax一下 ---------------------
        gates = torch.softmax(gates, dim=1)
        
        gated_y = x_p * gates[:, [0], :, :] + x_b * gates[:, [1], :, :] # 根据之前算出来的2通道权重进行加权 （B，C/2，H*2，W*2）
        if self.factor == 4:  # 空间分辨率依然是原来的 2倍（面积变为4倍），但通道数保持不变（依然是 C）
            gated_y = self.conv(gated_y) # 卷积通道从C/2到C
        out = gated_y.permute(0, 2, 3, 1)  # （B，H*2，W*2，C/2）
        if self.factor == 2: # 空间分辨率（4HW）变成原来的 2倍（面积变为4倍），通道数减半（C -> C/2）
            out = out.view(B, -1, channels // 2) # 中间合并为L 
        return out


class ESTBDecoderStage(nn.Module):

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        upsample=None,
        use_checkpoint=False,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList(
            [
                ESTB(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if i % 2 == 0 else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )
        if upsample is not None:
            self.upsample = DGU(input_resolution, in_channels=dim, scale_factor=2)
        else:
            self.upsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        multiscale_feature = x
        if self.upsample is not None:
            x = self.upsample(x)
        return (x, multiscale_feature)


# 根据参数堆叠depth个ESTB，可选checkpoint和downsample
class ESTBEncoderStage(nn.Module):

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList(
            [
                ESTB(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    # 偶数 block shift_size=0，奇数 block shift_size=window_size//2，交替使用普通窗口和移位窗口
                    shift_size=0 if i % 2 == 0 else window_size // 2, 
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                )
                for i in range(depth) # 堆 depth 个 ESTB
            ]
        )
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint: # 是否把前向计算的中间值储存在显存里，还是反向传播的时候重新链式计算，用计算时间换显存
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
            multiscale_feature = x # 每层保存 multiscale_feature（下采样前的特征），供解码器跳连
        if self.downsample is not None: # 可选的使用SPM
            x = self.downsample(x)
        return (x, multiscale_feature)


# 计算出KQV之后分两支，一支低频进行多头注意力，一支高频进行深度卷积 然后相加之后得到权重之后加权
class FDFM(nn.Module):
    """Frequency-domain Decomposition and Fusion Module."""

    def __init__(self, dim, input_resolution, num_heads, window_size, shift_size):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.attn = WindowSelfAttention(dim, window_size, num_heads)
        self.register_buffer("attn_mask", None, persistent=False)
        self.conv = nn.Conv2d(
            dim, dim, kernel_size=5, padding=2, groups=dim, padding_mode="reflect"
        )
        self.V = nn.Conv2d(dim, dim, 1)
        self.QK = nn.Conv2d(dim, dim * 2, 1)
        self.pointwise_conv1 = nn.Conv2d(dim, dim, 1)
        self.pointwise_conv2 = nn.Conv2d(dim, dim, 1)
        self.softmax = nn.Softmax(dim=-1)

        # ------------- change1 FDFM最后高低频通道融合的时候对（B，C，1，1）进行sigmod ------------------
        # 得到一个B，C维度上在（0，1）？
        self.sigmod = nn.Sigmoid()

    def forward(self, x):
        B, channels, H, W = x.shape
        V = self.V(x)  # 1*1conv（B，C，W，H）
        QK = self.QK(x) # 1*1conv（B，2C，W，H）
        QKV = torch.cat([QK, V], dim=1)  # （B，3C，W，H）
        shifted_QKV = self.pad_attention_windows(QKV, self.shift_size > 0) # 根据是否shift来进行窗口 padding + 移位
        Ht, Wt = shifted_QKV.shape[2:]

        # --------------------- change1 舍去无意义的attn_mask --------------------------
        # if self.shift_size > 0 and (
        #     self.attn_mask is None
        #     or self.attn_mask.shape[-1] != self.window_size**2
        #     or self.attn_mask.device != x.device
        # ):
        #     self.attn_mask = self.build_attention_mask(Ht, Wt, x.device) # 构建 attention mask


        # 低频部分自注意力 -- 划分窗口 → 窗口内自注意力 → 合并窗口 → 裁剪回原尺寸。
        shifted_QKV = shifted_QKV.permute(0, 2, 3, 1)
        qkv = partition_windows(shifted_QKV, self.window_size)

        # --------------------- change1 舍去无意义的attn_mask --------------------------
        self.attn_mask = None

        attn_windows = self.attn(qkv, self.attn_mask)
        shifted_out = merge_windows(attn_windows, self.window_size, Ht, Wt)
        out = shifted_out[
            :, self.shift_size : self.shift_size + H, self.shift_size : self.shift_size + W, :
        ]
        attn_out = out.permute(0, 3, 1, 2)
        # 高频 -- 深度卷积groups=dim 每个通道独立卷积
        conv_out = self.conv(V)
        # 分支相加
        addition = conv_out + attn_out

        # 全局平均池化得到每个通道的标量； （B，C，1，1）？
        weight = F.avg_pool2d(addition, addition.size()[2:]).view(
            addition.size(0), addition.size(1), 1, 1)
        
        # ------------- change1 FDFM最后高低频通道融合的时候对（B，C，1，1）进行sigmod ------------------
        weight = self.sigmod(weight)

        # 两个 1×1 卷积分别处理 addition，按通道权重加权融合
        x = self.pointwise_conv1(addition) * weight + self.pointwise_conv2(addition) * (1 - weight)
        return x

        # --------------------- change1 舍去无意义的attn_mask --------------------------
    # def build_attention_mask(self, H, W, device):
        if self.shift_size == 0:
            return None
        img_mask = torch.zeros((1, H, W, 1), device=device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = partition_windows(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows[0].unsqueeze(0) - mask_windows[0].unsqueeze(1)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
            attn_mask == 0, float(0.0)
        )
        attn_mask = attn_mask.unsqueeze(0).repeat(self.num_heads, 1, 1)
        return attn_mask

    # 对x操作补0使得刚好是窗口大小的整倍数
    def pad_attention_windows(self, x, shift=False):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        if shift:
            x = F.pad(
                x,
                (
                    self.shift_size,
                    (self.window_size - self.shift_size + mod_pad_w) % self.window_size,
                    self.shift_size,
                    (self.window_size - self.shift_size + mod_pad_h) % self.window_size,
                ),
                mode="reflect",
            )
        else:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), "reflect")
        return x


# 用偏差LN得到标准化x，进行FDFM，变换回x，残差连接，然后标准化x，进行CPRC，然后变换回x，残差连接
class ESTB(nn.Module): # Enhanced Swin Transformer Block
    """Enhanced Swin Transformer Block."""

    def __init__(
        self,
        dim,
        input_resolution,
        num_heads,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size

        # -------------- change1 ESTB中两个norm用RescaleLayerNorm --------------------
        self.norm1 = RescaleLayerNorm(dim)
        self.norm2 = RescaleLayerNorm(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = CPRC(in_features=dim, hidden_features=mlp_hidden_dim)
        self.fdfm = FDFM(dim, input_resolution, num_heads, self.window_size, self.shift_size)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, channels = x.shape
        x = x.view(B, H, W, channels).permute(0, 3, 1, 2)
        shortcut = x
        x, rescale, rebias = self.norm1(x)
        x = self.fdfm(x)
        x = x * rescale + rebias
        x = shortcut + x
        shortcut = x
        x, rescale, rebias = self.norm2(x)
        x = self.mlp(x)
        x = x * rescale + rebias
        x = shortcut + x
        x = x.view(B, channels, H * W).permute(0, 2, 1)
        return x


# 对ESTB里的qkv -- （B，N--token数，3*dim）进行处理窗内注意力计算， 得到结果（B，N，dim）
class WindowSelfAttention(nn.Module):

    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** (-0.5)
        relative_positions = self.relative_position_coordinates(window_size)
        self.register_buffer("relative_positions", relative_positions)
        self.meta = nn.Sequential(
            nn.Linear(2, 256, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_heads, bias=True),
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv, attn_mask=None):
        """Attend to qkv shaped (window_batch, tokens, 3 * dim).

        attn_mask has shape (num_heads, tokens, tokens), or is None.
        """
        B_, N, _ = qkv.shape # B_是B*nW?，N是窗内token数（win*win），head是注意力头数，dim/head
        qkv = qkv.reshape(B_, N, 3, self.num_heads, self.dim // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = (qkv[0], qkv[1], qkv[2]) # B_，h，N，C/h
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)# B_，h，N，N，   N = win方
        relative_position_bias = self.meta(self.relative_positions) # 生成距离矩阵【win方，win方，2】 变换成【win方，win方，head】
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous() # 变成【head，win方，win方】
        attn = attn + relative_position_bias.unsqueeze(0) # 偏置变为（1，head，win方，win方）加到attn（qK/根号d）上
        if attn_mask is not None: # 是否shift加mask
            attn = attn + attn_mask.unsqueeze(0)
        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, self.dim) # 计算后尺度不变
        return x

    def relative_position_coordinates(self, window_size):
        coords = torch.arange(window_size) # 生成一维序列 【0，win-1】
        # 生成两个win*win矩阵，一个是【[0,...,0],...[win-1,...,win-1]】 一个是【[0,1,...,win-1],...】
        coords = torch.stack(torch.meshgrid([coords, coords], indexing="ij")) 
        coords_flatten = torch.flatten(coords, 1) # 展平为2*（win*win=N） 一个表示行坐标一个表示列坐标
        # 利用（2，N，1） - （2，1，N） 得到（2，N，N）
        relative_positions = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        #换位置（N，N，2） 前两个维度【i，j】表示token_i和tonken_j的行差和列差
        relative_positions = relative_positions.permute(1, 2, 0).contiguous()
        # sign（x） * log（1+|x|） 对距离进行对数压缩。距离越远，坐标差值被压缩得越小；同时保留方向的正负号
        relative_positions_log = torch.sign(relative_positions) * torch.log1p(
            relative_positions.abs().float()
        )
        return relative_positions_log


# 下面切割反向操作，拼回 (B, H, W, C)
def merge_windows(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

# 把 (B, H, W, C) 切成 (B * num_windows, window_size², C)
def partition_windows(x, window_size):
    B, H, W, channels = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, channels)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size**2, channels)
    return windows


# 1×1 Conv 升维 → PReLU → 1×1 Conv 降维      整个代替作为mlp
class CPRC(nn.Module):
    """Conv-PReLU-Conv feed-forward component."""

    def __init__(self, in_features, hidden_features=None, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.mlp = nn.Sequential(
            nn.Conv2d(in_features, hidden_features, 1),
            nn.PReLU(),
            nn.Conv2d(hidden_features, out_features, 1),
        )

    def forward(self, x):
        return self.mlp(x)


# padding = kernel_size // 2，保证 stride=1 时空间尺寸不变 
# transmission.py 和 radiance.py 里用来把输入通道投影到 32 通道
def spatial_projection(in_channels, out_channels, kernel_size, stride=1, bias=False):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size, padding=kernel_size // 2, stride=stride, bias=bias
    )
