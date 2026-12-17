"""Polarization and TGI transmission estimation."""

import functools
import torch
from torch import nn
from .normalization import spatial_normalization
from .layers import (
    PatchEmbedding,
    RescaleLayerNorm,
    SPM,
    DGU,
    ESTBEncoderStage,
    ESTBDecoderStage,
    spatial_projection,
    EH,
    DFFM,
)


# 对应论文 Stage 1：透射估计 实现由I_pa估计AP TP 得到T_pa 由I_a得到T_a 最后得到T_VIS
class TransmissionEstimation(nn.Module):
    """N1/N4 parameter estimation and transmission fusion."""

    def __init__(self, image_size=(240, 320)):
        super(TransmissionEstimation, self).__init__()

        feature_width = 32
        norm_type = "instance"
        channels = 3
        token_dim = 32 # 输入投影后的特征通道数，也是 token 维度
        patch_size = 2  # PatchEmbedding 用 2×2 卷积下采样
        norm_layer2 = nn.LayerNorm
        depths = (2, 2, 2) # 编码器/解码器每个阶段堆 2 个 ESTB，共 6 个 ESTB
        num_heads = (2, 8, 16)  # 三个阶段的注意力头数，随通道翻倍而增加
        window_size = 10 # FDFM 的窗口大小。240*320经过3次下采样之后最深层特征 30×40，窗口 10，正好 3×4 个窗口
        mlp_ratio = (2, 2, 4) # CPRC 的隐藏层倍率
        drop_rate = 0.0 # 随机深度，训练正则化

        qkv_bias = True
        qk_scale = None
        patch_norm = True
        attn_drop_rate = 0.0
        drop_path_rate = 0.1
        bias = False
        self.patch_norm = patch_norm
        self.num_layers = len(depths)
        self.num_features = int(token_dim * 2 ** (self.num_layers - 1))
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.token_dim = token_dim

        # 输入时32通道的240*320 经过patch后变成32通道的 120*160长的token序列
        # 进行kernel=2 stride=2的卷积 C_in=C_out=32
        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size, # 2
            in_chans=token_dim, # 32
            token_dim=token_dim, # 32
            norm_layer=norm_layer2 if self.patch_norm else None,
        )

        patch_resolution = self.patch_embedding.patch_resolution
        self.patch_resolution = patch_resolution
        norm_layer = spatial_normalization(norm_type)
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func != nn.BatchNorm2d
        else:
            use_bias = norm_layer != nn.BatchNorm2d

        # 四个估计头EH 进行1*1卷积改变通道数然后sigmod激活
        self.airlight_dop_eh = EH(feature_width, channels)      # 32->3 输出AP
        self.transmission_dop_eh = EH(feature_width, channels)  # 32->3 输出TP
        self.tgi_transmission_eh = EH(feature_width, 3)         # 32->3 输出T_a
        self.transmission_eh = EH(feature_width, channels)      # 32->3 输出T_VIS

        # 输入6通道是 物理透射＋TGI透射 输出32通道
        # 1×1 Conv → InstanceNorm → LeakyReLU → 3×3 Conv → InstanceNorm → LeakyReLU → 1×1 Conv
        self.dffm = DFFM(6, feature_width, norm_type=norm_type, bias=use_bias)

        # N4输入通道投影 1->32  其中是3*3卷积 padding=3//2，保持图像尺寸
        self.n4_input_projection = nn.Sequential(
            spatial_projection(1, out_channels=32, kernel_size=3, bias=bias)
        )

        # 解码器输出是 120×160（patch_resolution），需要上采样回 240×320
        self.image_dgu = DGU(
            input_resolution=(patch_resolution[0], patch_resolution[1]),
            in_channels=token_dim,
            scale_factor=4, # 在 DGU 里表示“面积 4 倍 = 空间 2 倍”，scale=4的情况下通道数不变
        )

        self.n4_encoder = nn.ModuleList() # TGI分支 
        # encode部分输入 token 形状 (B, L, C) ESTB 内部会 reshape 成 (B, C, H, W) 做 FDFM 和 CPRC，再 reshape 回 token
        # encoder一共3层，每层2个ESTB块，一个W一个SW，第1，2层下采样，每层返回下采样后的 x 和当前尺度的 multiscale_feature供跳连
        for i_layer in range(self.num_layers): # num_layers = 3 ，i_layer = [0,1,2]
            # depth=2个ESTB堆叠中偶数 block shift_size=0，奇数 block shift_size=window_size//2，交替使用普通窗口和移位窗口
            layer = ESTBEncoderStage( # 根据参数堆叠depth=2个ESTB，可选checkpoint和downsample
                dim=int(token_dim * 2**i_layer), # token , 2*token , 4*token
                input_resolution=(
                    patch_resolution[0] // 2**i_layer, # H , H/2 , H/4
                    patch_resolution[1] // 2**i_layer,
                ),
                depth=depths[i_layer], # depth = 2
                num_heads=num_heads[i_layer], # num_head = [2,8,16]
                window_size=window_size,
                mlp_ratio=mlp_ratio[i_layer], # （2，2，4）
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=RescaleLayerNorm,
                downsample=SPM if i_layer < self.num_layers - 1 else None, 
                use_checkpoint=False,
            )
            self.n4_encoder.append(layer) # 3个Stage第 0、1 层后接 SPM 下采样，每个里面2个ESTB一个W一个SW
        self.n4_decoder = nn.ModuleList()
        self.n4_skip_projection = nn.ModuleList()  # 解码器第 1、2 层拼接编码器对应尺度的特征，经 Linear 降维
        for i_layer in range(self.num_layers):
            concat_linear = (
                nn.Linear(
                    2 * int(token_dim * 2 ** (self.num_layers - 1 - i_layer)),
                    int(token_dim * 2 ** (self.num_layers - 1 - i_layer)),
                )
                if i_layer > 0 # 三元表达式
                else nn.Identity()
            )
            layer_up = ESTBDecoderStage(
                dim=int(token_dim * 2 ** (self.num_layers - 1 - i_layer)),
                input_resolution=(
                    patch_resolution[0] // 2 ** (self.num_layers - 1 - i_layer),
                    patch_resolution[1] // 2 ** (self.num_layers - 1 - i_layer),
                ),
                depth=depths[self.num_layers - 1 - i_layer],
                num_heads=num_heads[self.num_layers - 1 - i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio[self.num_layers - 1 - i_layer],
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[
                    sum(depths[: self.num_layers - 1 - i_layer]) : sum(
                        depths[: self.num_layers - 1 - i_layer + 1]
                    )
                ],
                norm_layer=RescaleLayerNorm,
                upsample=DGU if i_layer < self.num_layers - 1 else None, # 第 0、1 层后接 DGU 上采样
                use_checkpoint=False,
            )
            self.n4_decoder.append(layer_up)
            self.n4_skip_projection.append(concat_linear)
        self.n4_encoder_norm = norm_layer2(self.num_features)  # nn.LayerNorm
        self.n4_decoder_norm = norm_layer2(self.token_dim)


        self.n1_encoder = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer_rgb = ESTBEncoderStage(
                dim=int(token_dim * 2**i_layer),
                input_resolution=(
                    patch_resolution[0] // 2**i_layer,
                    patch_resolution[1] // 2**i_layer,
                ),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio[i_layer],
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=RescaleLayerNorm,
                downsample=SPM if i_layer < self.num_layers - 1 else None,
                use_checkpoint=False,
            )
            self.n1_encoder.append(layer_rgb)
        self.n1_decoder = nn.ModuleList()
        self.n1_skip_projection = nn.ModuleList()
        for i_layer in range(self.num_layers):
            concat_linear_rgb = (
                nn.Linear(
                    2 * int(token_dim * 2 ** (self.num_layers - 1 - i_layer)),
                    int(token_dim * 2 ** (self.num_layers - 1 - i_layer)),
                )
                if i_layer > 0
                else nn.Identity()
            )
            layer_up_rgb = ESTBDecoderStage(
                dim=int(token_dim * 2 ** (self.num_layers - 1 - i_layer)),
                input_resolution=(
                    patch_resolution[0] // 2 ** (self.num_layers - 1 - i_layer),
                    patch_resolution[1] // 2 ** (self.num_layers - 1 - i_layer),
                ),
                depth=depths[self.num_layers - 1 - i_layer],
                num_heads=num_heads[self.num_layers - 1 - i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio[self.num_layers - 1 - i_layer],
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[
                    sum(depths[: self.num_layers - 1 - i_layer]) : sum(
                        depths[: self.num_layers - 1 - i_layer + 1]
                    )
                ],
                norm_layer=RescaleLayerNorm,
                upsample=DGU if i_layer < self.num_layers - 1 else None,
                use_checkpoint=False,
            )
            self.n1_decoder.append(layer_up_rgb)
            self.n1_skip_projection.append(concat_linear_rgb)
        # --------- change1 encode和decode的norm用LN -----------------------------
        self.n1_encoder_norm = norm_layer2(self.num_features)
        self.n1_decoder_norm = norm_layer2(self.token_dim)
        self.n1_input_projection = nn.Sequential(  # k=3，p=3//2，尺寸不变改变通道
            spatial_projection(9, out_channels=32, kernel_size=3, bias=bias)
        )


        self.f1_encoder = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer_fusion = ESTBEncoderStage(
                dim=int(token_dim * 2**i_layer),
                input_resolution=(
                    patch_resolution[0] // 2**i_layer,
                    patch_resolution[1] // 2**i_layer,
                ),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio[i_layer],
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=RescaleLayerNorm,
                downsample=SPM if i_layer < self.num_layers - 1 else None,
                use_checkpoint=False,
            )
            self.f1_encoder.append(layer_fusion)
        self.f1_decoder = nn.ModuleList()
        self.f1_skip_projection = nn.ModuleList()
        for i_layer in range(self.num_layers):
            concat_linear_fusion = (
                nn.Linear(
                    2 * int(token_dim * 2 ** (self.num_layers - 1 - i_layer)),
                    int(token_dim * 2 ** (self.num_layers - 1 - i_layer)),
                )
                if i_layer > 0
                else nn.Identity()
            )
            layer_up_fusion = ESTBDecoderStage(
                dim=int(token_dim * 2 ** (self.num_layers - 1 - i_layer)),
                input_resolution=(
                    patch_resolution[0] // 2 ** (self.num_layers - 1 - i_layer),
                    patch_resolution[1] // 2 ** (self.num_layers - 1 - i_layer),
                ),
                depth=depths[self.num_layers - 1 - i_layer],
                num_heads=num_heads[self.num_layers - 1 - i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio[self.num_layers - 1 - i_layer],
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[
                    sum(depths[: self.num_layers - 1 - i_layer]) : sum(
                        depths[: self.num_layers - 1 - i_layer + 1]
                    )
                ],
                norm_layer=RescaleLayerNorm,
                upsample=DGU if i_layer < self.num_layers - 1 else None,
                use_checkpoint=False,
            )
            self.f1_decoder.append(layer_up_fusion)
            self.f1_skip_projection.append(concat_linear_fusion)
        # --------- change1 encode和decode的norm用LN -----------------------------
        self.f1_encoder_norm = norm_layer2(self.num_features)
        self.f1_decoder_norm = norm_layer2(self.token_dim)


    # 输入经过初始映射的tgi 得到(x, residual, x_downsample, encoder_feature)
    def encode_tgi(self, x):
        encoder_feature = []
        residual = x # 初始的x
        x = self.patch_embedding(x) # 120*160 x token_dim
        x_downsample = []
        for layer in self.n4_encoder:
            x_downsample.append(x) # [120*160初始x由patch下采样，60*80SPM下，30*40SPM下]
            x, multiscale_feature = layer(x) # 每层保存 multiscale_feature（下采样前注意力计算后的特征），供解码器跳连，
            encoder_feature.append(multiscale_feature) # 即上述downsample3个进行注意力计算后结果
        x = self.n4_encoder_norm(x) # 3层后的x
        return (x, residual, x_downsample, encoder_feature)

    # 输入encode_tgi 输出的x和x_downsample
    def decode_tgi(self, x, x_downsample):
        decoder_feature = []
        for inx, layer_up in enumerate(self.n4_decoder): # 先堆积的是token*2*{3-1-0}，最上面一层
            if inx == 0:
                x, multiscale_feature = layer_up(x) # 最深一层不用跳连
            else:
                x = torch.cat([x, x_downsample[2 - inx]], -1) # downsample【1，0】 -> 60*80 , 120*160
                x = self.n4_skip_projection[inx](x) # inx=0无，后面有
                x, multiscale_feature = layer_up(x)
            decoder_feature.insert(0, multiscale_feature) # multiscale_feature 是这一层提取的多尺度特征，被 insert 存起来，高尺度在前
        x = self.n4_decoder_norm(x)
        return (x, decoder_feature)

    def decode_image_features(self, x):
        x = self.image_dgu(x)  # DGU 上采样 120×160 → 240×320，输出 32 通道
        x = x.permute(0, 3, 1, 2) # (B, H, W, C) → (B, C, H, W)
        return x

    def encode_vlp(self, x):
        encoder_feature = []
        residual = x
        x = self.patch_embedding(x)
        x_downsample = []
        for layer in self.n1_encoder:
            x_downsample.append(x)
            x, multiscale_feature = layer(x)
            encoder_feature.append(multiscale_feature)
        x = self.n1_encoder_norm(x)
        return (x, residual, x_downsample, encoder_feature)

    def decode_vlp(self, x, x_downsample):
        decoder_feature = []
        for inx, layer_up in enumerate(self.n1_decoder):
            if inx == 0:
                x, multiscale_feature = layer_up(x)
            else:
                x = torch.cat([x, x_downsample[2 - inx]], -1)
                x = self.n1_skip_projection[inx](x)
                x, multiscale_feature = layer_up(x)
            decoder_feature.insert(0, multiscale_feature)
        x = self.n1_decoder_norm(x)
        return (x, decoder_feature)

    def encode_transmission_fusion(self, x):
        encoder_feature = []
        residual = x
        x = self.patch_embedding(x)
        x_downsample = []
        for layer in self.f1_encoder:
            x_downsample.append(x)
            x, multiscale_feature = layer(x)
            encoder_feature.append(multiscale_feature)
        x = self.f1_encoder_norm(x)
        return (x, residual, x_downsample, encoder_feature)

    def decode_transmission_fusion(self, x, x_downsample):
        decoder_feature = []
        for inx, layer_up in enumerate(self.f1_decoder):
            if inx == 0:
                x, multiscale_feature = layer_up(x)
            else:
                x = torch.cat([x, x_downsample[2 - inx]], -1)
                x = self.f1_skip_projection[inx](x)
                x, multiscale_feature = layer_up(x)
            decoder_feature.insert(0, multiscale_feature)
        x = self.f1_decoder_norm(x)
        return (x, decoder_feature)

    def forward(self, vlp, intensity, polarization_difference, tgi):

        gated_fea1 = self.n4_input_projection(tgi) # tgi映射到32通道
        # 返回(x, residual, x_downsample, encoder_feature)最后的x，最初的x，三次下采样之后的x，三次下采样之后经过注意力计算的x
        x_gated, residual, x_downsample, gated_encode_feature = self.encode_tgi(gated_fea1)
        # 返回处理后的x和中间处理的结果
        x_gated2, gated_decode_feature = self.decode_tgi(x_gated, x_downsample)
        # 最后处理后 从120*160上采样到 240*320原尺寸 32通道
        T_hat1 = self.decode_image_features(x_gated2)
        # 最后经过1*1conv使通道数改变 -> sigmod激活
        tgi_transmission = self.tgi_transmission_eh(T_hat1)
 
        rgb_fea1 = self.n1_input_projection(vlp) # I_pa映射到32通道
        x, residual, x_downsample, rgb_encode_feature = self.encode_vlp(rgb_fea1)
        backbone_out1, rgb_decode_feature = self.decode_vlp(x, x_downsample)
        backbone_out1 = self.decode_image_features(backbone_out1)
        airlight_dop = self.airlight_dop_eh(backbone_out1)
        transmission_dop = self.transmission_dop_eh(backbone_out1)

        # Polarization model: T = (I * P - I * P_A) / (P_T - P_A).
        with torch.autocast(device_type=vlp.device.type, enabled=False):
            physical_transmission = torch.clamp(
                (polarization_difference.float() - intensity.float() * airlight_dop.float())
                / (transmission_dop.float() - airlight_dop.float() + 1e-07),
                min=0,
                max=1,
            )
        cat2 = torch.cat([physical_transmission, tgi_transmission], dim=1)

        feature2 = self.dffm(cat2) # 1×1 降维整合 → 3×3 局部上下文 → 1×1 调整输出
        x, residual, x_downsample, rgb_encode_feature = self.encode_transmission_fusion(feature2)
        backbone_out3, rgb_decode_feature = self.decode_transmission_fusion(x, x_downsample)
        backbone_out3 = self.decode_image_features(backbone_out3)
        transmission = self.transmission_eh(backbone_out3)

        return (airlight_dop, transmission_dop, tgi_transmission, transmission) #这4个输出都是3通道
