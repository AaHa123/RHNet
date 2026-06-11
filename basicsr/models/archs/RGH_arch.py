"""
Retinex-Haar

Purpose
-------
This file intentionally contains ONLY Retinex/Haar base experiments.

3) RetinexHaarI0_RetinexOnly
   Haar residual from img only.
   output base = img + img*M_raw, return M_raw for RawGainL1Loss.

"""

from __future__ import annotations

from typing import Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """
    Channel-wise LayerNorm for image restoration.
    Input:  [B, C, H, W]
    Output: [B, C, H, W]
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias

class GatedDconvFFN(nn.Module):
    """
    Image-restoration-friendly FFN.

    Structure:
        1x1 expand
        3x3 depth-wise conv
        GELU gate
        1x1 project
    """
    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        hidden = dim * expansion

        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=True)
        self.dwconv = nn.Conv2d(
            hidden * 2,
            hidden * 2,
            kernel_size=3,
            padding=1,
            groups=hidden * 2,
            bias=True
        )
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x = self.dwconv(x)
        x1, x2 = x.chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

##==============卷积============
class ConvInDW(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.conv = nn.Sequential(
            # 深度卷积：单通道滤波
            nn.Conv2d(in_channels, in_channels, 3, 1, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            # 逐点卷积：升维
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
    def forward(self, x):
        return self.conv(x)

# 直接用你已有的WTConv作为输入层



class AntiAliasAvgDownsample(nn.Module):
    '''
    Blur + AvgPool
    优点：无参数，同时保留 anti-alias。
    缺点：不如 depth-wise conv 灵活。
    '''
    def __init__(self, dim: int, r: int = 16):
        super().__init__()
        self.r = r

        blur = torch.tensor(
            [[1.0, 2.0, 1.0],
             [2.0, 4.0, 2.0],
             [1.0, 2.0, 1.0]]
        )
        blur = blur / blur.sum()
        blur = blur.view(1, 1, 3, 3).repeat(dim, 1, 1, 1)
        self.register_buffer("blur_kernel", blur, persistent=False)

    def forward(self, x):
        kernel = self.blur_kernel.to(device=x.device, dtype=x.dtype)
        x = F.conv2d(x, kernel, padding=1, groups=x.shape[1])
        x = F.avg_pool2d(x, kernel_size=self.r, stride=self.r)
        return x

class AvgPWDownsample(nn.Module):
    '''
    参数量：c^2+c
    保留通道混合能力
    '''
    def __init__(self, dim: int, r: int = 16):
        super().__init__()
        self.r = r
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

    def forward(self, x):
        x = F.avg_pool2d(x, kernel_size=self.r, stride=self.r)
        x = self.proj(x)
        return x

class AntiAliasDWDownsample(nn.Module):
    """
    Blur + strided depth-wise convolution.

    This is safer than pure strided convolution because the blur step
    suppresses high-frequency aliasing before downsampling.
    """
    def __init__(self, dim: int, r: int = 16):
        super().__init__()
        self.r = r

        blur = torch.tensor(
            [[1.0, 2.0, 1.0],
             [2.0, 4.0, 2.0],
             [1.0, 2.0, 1.0]]
        )
        blur = blur / blur.sum()
        blur = blur.view(1, 1, 3, 3).repeat(dim, 1, 1, 1)
        self.register_buffer("blur_kernel", blur, persistent=False)

        k_size = 2 * r - 1
        pad = k_size // 2

        self.dw_down = nn.Conv2d(
            dim,
            dim,
            kernel_size=k_size,
            stride=r,
            padding=pad,
            groups=dim,
            bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel = self.blur_kernel.to(device=x.device, dtype=x.dtype)
        x = F.conv2d(x, kernel, padding=1, groups=x.shape[1])
        x = self.dw_down(x)
        return x


class IlluminationEstimator3ch(nn.Module):
    """5ch [RGB, mean, max] → 3ch"""
    def __init__(self, n_feat: int = 40):
        super().__init__()
        self.conv1 = nn.Conv2d(5, n_feat, 1, bias=True)
        self.depth_conv = nn.Conv2d(n_feat, n_feat, 3, 1, padding=1, groups=n_feat, bias=True)
        self.conv2 = nn.Conv2d(n_feat, 3, 1, bias=True)

    def forward(self, img):
        mean_c = img.mean(dim=1, keepdim=True)
        max_c, _ = torch.max(img, dim=1, keepdim=True)
        prior = torch.cat([img, mean_c, max_c], dim=1)
        feat = self.conv1(prior)
        feat = self.depth_conv(feat)
        illum = self.conv2(feat)
        return feat, illum


# ============================================================
# Block and U-Net
# ============================================================

class IFDBlockHaarI2V(nn.Module):
    def __init__(self, dim, num_heads=4, r=16,
                 attn_chunk_size=4096, use_sdpa=False,
                 ffn_expansion=2, n_feat=40, bottleneck_ratio=0.5):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = HaarLLGlobalAttentionI2V(
            dim=dim, num_heads=num_heads, r=r,
            attn_chunk_size=attn_chunk_size, use_sdpa=use_sdpa,
            n_feat=n_feat, bottleneck_ratio=bottleneck_ratio,
        )
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GatedDconvFFN(dim, expansion=ffn_expansion)

    def forward(self, x, illum_feat=None):
        xa, il = self.attn(self.norm1(x), illum_feat=illum_feat)
        x = x + xa
        x = x + self.ffn(self.norm2(x))
        return x


class UNetIFDHaarI2V(nn.Module):
    """each block uses HaarLLGlobalAttentionI2V."""
    def __init__(self, in_dim=40, n_feat=40, level=2, num_blocks=(1, 2, 2),
                 num_heads=4, r=16, attn_chunk_size=4096,
                 use_sdpa=False, ffn_expansion=2, bottleneck_ratio=0.5):
        super().__init__()
        self.level = level
        self.dim = n_feat
        self.embedding = nn.Conv2d(in_dim, n_feat, 3, 1, 1, bias=False)

        self.embedding2 = nn.Conv2d(3, self.dim, 3, 1, 1, bias=False)

        dim_level = n_feat
        self.enc_blocks = nn.ModuleList()
        self.enc_down = nn.ModuleList()
        for i in range(level):
            self.enc_blocks.append(nn.ModuleList([
                IFDBlockHaarI2V(dim=dim_level, num_heads=num_heads, r=r,
                                attn_chunk_size=attn_chunk_size, use_sdpa=use_sdpa,
                                ffn_expansion=ffn_expansion, n_feat=n_feat,
                                bottleneck_ratio=bottleneck_ratio)
                for _ in range(num_blocks[i])
            ]))
            self.enc_down.append(nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False))
            dim_level *= 2

        self.mid_blocks = nn.ModuleList([
            IFDBlockHaarI2V(dim=dim_level, num_heads=num_heads, r=r,
                            attn_chunk_size=attn_chunk_size, use_sdpa=use_sdpa,
                            ffn_expansion=ffn_expansion, n_feat=n_feat,
                            bottleneck_ratio=bottleneck_ratio)
            for _ in range(num_blocks[-1])
        ])

        self.dec_up = nn.ModuleList()
        self.dec_fusion = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in range(level):
            self.dec_up.append(nn.ConvTranspose2d(dim_level, dim_level // 2, 2, 2, bias=False))
            self.dec_fusion.append(nn.Conv2d(dim_level, dim_level // 2, 1, bias=False))
            self.dec_blocks.append(nn.ModuleList([
                IFDBlockHaarI2V(dim=dim_level // 2, num_heads=num_heads, r=r,
                                attn_chunk_size=attn_chunk_size, use_sdpa=use_sdpa,
                                ffn_expansion=ffn_expansion, n_feat=n_feat,
                                bottleneck_ratio=bottleneck_ratio)
                for _ in range(num_blocks[level - 1 - i])
            ]))
            dim_level //= 2

        self.mapping = nn.Conv2d(n_feat, in_dim, 3, 1, 1, bias=False)

    def forward(self, x, illum_feat=None):
        fea = self.embedding(x)  # 传入的是特征
        #fea = self.embedding2(x) #传入 I*img+img，3ch
        _, _, h, w = fea.shape
        fea_encoder = []
        dh, dw = h, w

        ## encoder
        for i in range(self.level):
            if_ = F.interpolate(illum_feat, (dh, dw), mode='bilinear', align_corners=False) if illum_feat is not None else None
            for blk in self.enc_blocks[i]:
                fea = blk(fea, illum_feat=if_)
            fea_encoder.append(fea)
            fea = self.enc_down[i](fea)
            dh //= 2
            dw //= 2

        if_ = F.interpolate(illum_feat, (dh, dw), mode='bilinear', align_corners=False) if illum_feat is not None else None
        for blk in self.mid_blocks:
            fea = blk(fea, illum_feat=if_)

        ## decoder
        for i in range(self.level):
            fea = self.dec_up[i](fea)
            dh *= 2
            dw *= 2
            skip = fea_encoder[self.level - 1 - i]
            fea = self.dec_fusion[i](torch.cat([fea, skip], dim=1))
            if_ = F.interpolate(illum_feat, (dh, dw), mode='bilinear', align_corners=False) if illum_feat is not None else None
            for blk in self.dec_blocks[i]:
                fea = blk(fea, illum_feat=if_)

        return self.mapping(fea)


# ============================================================
# Haar DWT / IDWT utilities, orthonormal 2x2 Haar basis
# ============================================================

def _pad_to_even(x: torch.Tensor):
    """Pad right/bottom by replication if H/W are odd. Returns padded tensor and crop size."""
    _, _, h, w = x.shape
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x, h, w


def haar_dwt2d(x: torch.Tensor):
    """
    Parameter-free 2D Haar DWT.

    x:  [B, C, H, W]
    LL/LH/HL/HH: [B, C, ceil(H/2), ceil(W/2)]

    Definitions are exactly invertible with haar_idwt2d below.
    """
    x, orig_h, orig_w = _pad_to_even(x)
    a = x[:, :, 0::2, 0::2]
    b = x[:, :, 0::2, 1::2]
    c = x[:, :, 1::2, 0::2]
    d = x[:, :, 1::2, 1::2]

    ll = 0.5 * (a + b + c + d)
    lh = 0.5 * (a - b + c - d)  # horizontal high-frequency
    hl = 0.5 * (a + b - c - d)  # vertical high-frequency
    hh = 0.5 * (a - b - c + d)  # diagonal high-frequency
    return ll, lh, hl, hh, orig_h, orig_w


def haar_idwt2d(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor,
                orig_h: int, orig_w: int):
    """Inverse of haar_dwt2d; crops possible padding back to original H/W."""
    a = 0.5 * (ll + lh + hl + hh)
    b = 0.5 * (ll - lh + hl - hh)
    c = 0.5 * (ll + lh - hl - hh)
    d = 0.5 * (ll - lh - hl + hh)

    bsz, ch, h2, w2 = ll.shape
    out = torch.empty(bsz, ch, h2 * 2, w2 * 2, device=ll.device, dtype=ll.dtype)
    out[:, :, 0::2, 0::2] = a
    out[:, :, 0::2, 1::2] = b
    out[:, :, 1::2, 0::2] = c
    out[:, :, 1::2, 1::2] = d
    return out[:, :, :orig_h, :orig_w]


def soft_shrink_wavelet(h: torch.Tensor, tau: torch.Tensor):
    """Differentiable soft-threshold for wavelet high-frequency coefficients."""
    return torch.sign(h) * F.relu(torch.abs(h) - tau)



# ============================================================
# Haar LL Global Attention + HF routing
# ============================================================

class HaarLLGlobalAttentionI2V(nn.Module):
    """
   Haar subbands.

    DWT(x) = LL, LH, HL, HH
      - LL: bottleneck global attention, optionally I2V-modulated on V.
      - LH/HL/HH: soft-shrink + per-channel/subband scale.
    IDWT reconstructs the full-resolution feature.

    This block is intentionally not a spatial dark gate. It routes by frequency:
      LL  -> semantic/global illumination path
      HF  -> local structure path with noise-aware shrinkage
    """
    def __init__(self, dim: int, num_heads: int = 4, r: int = 16,
                 attn_chunk_size: int = 4096, use_sdpa: bool = False,
                 n_feat: int = 40, bottleneck_ratio: float = 0.5,
                 shrink_init: float = -9.0, hf_scale: float = 0.10):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.attn_chunk_size = attn_chunk_size
        self.use_sdpa = use_sdpa
        self.hf_scale = hf_scale

        mid = max(num_heads, int(dim * bottleneck_ratio))
        # ensure mid divisible by heads
        mid = max(num_heads, (mid // num_heads) * num_heads)
        self.mid = mid
        self.head_dim = mid // num_heads
        self.scale = self.head_dim ** -0.5

        # LL bottleneck global attention. LL spatial size is H/2 x W/2,
        # so use r//2 to keep roughly the same K/V anchor count as 1.52c/4.4.
        r_ll = max(1, r // 2)
        self.ll_reduce = nn.Conv2d(dim, mid, 1, bias=False)

        self.q_proj = nn.Conv2d(mid, mid, 1, bias=False)
        self.down = AntiAliasDWDownsample(mid, r=r_ll)
        self.k_proj = nn.Conv2d(mid, mid, 1, bias=False)
        self.v_proj = nn.Conv2d(mid, mid, 1, bias=False)

        # Illumination-to-Value on LL path only.
        self.i2v_proj = nn.Conv2d(n_feat, mid, 1, bias=True)
        nn.init.zeros_(self.i2v_proj.weight)
        nn.init.zeros_(self.i2v_proj.bias)
        self.gamma = nn.Parameter(torch.zeros(1, mid, 1, 1))

        self.ll_expand = nn.Conv2d(mid, dim, 1, bias=True)

        # High-frequency wavelet routing: subband-wise [LH, HL, HH] channel scale and threshold.
        # scale = 1 + hf_scale * tanh(raw), initialized as 1.
        self.hf_scale_raw = nn.Parameter(torch.zeros(1, 3, dim, 1, 1))
        # tau = softplus(raw), initialized near zero to start close to identity on HF.
        self.hf_tau_raw = nn.Parameter(torch.full((1, 3, dim, 1, 1), shrink_init))

        # final projection, same role as attention proj in EXP4.4.
        self.proj = nn.Conv2d(dim, dim, 1, bias=True)

    def _reshape_q(self, q: torch.Tensor):
        b, c, h, w = q.shape
        q = q.view(b, self.num_heads, self.head_dim, h * w)
        return q.permute(0, 1, 3, 2).contiguous()  # [B, heads, N, d]

    def _reshape_k(self, k: torch.Tensor):
        b, c, h, w = k.shape
        return k.view(b, self.num_heads, self.head_dim, h * w)  # [B, heads, d, M]

    def _reshape_v(self, v: torch.Tensor):
        b, c, h, w = v.shape
        v = v.view(b, self.num_heads, self.head_dim, h * w)
        return v.permute(0, 1, 3, 2).contiguous()  # [B, heads, M, d]

    def _chunked_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        _, _, n, _ = q.shape
        outs = []
        for start in range(0, n, self.attn_chunk_size):
            end = min(start + self.attn_chunk_size, n)
            q_part = q[:, :, start:end, :]
            attn = torch.matmul(q_part, k) * self.scale
            attn = F.softmax(attn, dim=-1)
            outs.append(torch.matmul(attn, v))
        return torch.cat(outs, dim=2)

    def _sdpa_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        b, heads, n, d = q.shape
        m = v.shape[2]
        q = q.reshape(b * heads, n, d)
        k = k.permute(0, 1, 3, 2).contiguous().reshape(b * heads, m, d)
        v = v.reshape(b * heads, m, d)
        out = F.scaled_dot_product_attention(q, k, v)
        return out.view(b, heads, n, d)

    def forward(self, x: torch.Tensor, illum_feat: torch.Tensor = None, return_diag: bool = False):
        b, c, h, w = x.shape

        # ---- Haar split ----
        ll, lh, hl, hh, orig_h, orig_w = haar_dwt2d(x)

        # ---- LL global attention ----
        ll_mid = self.ll_reduce(ll) # conv2d
        q = self.q_proj(ll_mid)  # conv2d
        ll_down = self.down(ll_mid) #AntiAliasDWDownsample
        k = self.k_proj(ll_down) #conv2d
        v = self.v_proj(ll_down) #conv2d

        if illum_feat is not None:
            v_illum = F.interpolate(illum_feat, size=ll_down.shape[2:], mode='bilinear', align_corners=False)
            v_mod = self.i2v_proj(v_illum)
            v = v * (1.0 + self.gamma * torch.tanh(v_mod))

        q = self._reshape_q(q)
        k = self._reshape_k(k)
        v = self._reshape_v(v)
        if self.use_sdpa:
            ll_attn = self._sdpa_attention(q, k, v) #Illumination-to-Value modulation
        else:
            ll_attn = self._chunked_attention(q, k, v) #

        h2, w2 = ll.shape[2:]
        ll_attn = ll_attn.permute(0, 1, 3, 2).contiguous().view(b, self.mid, h2, w2)
        ll_out = self.ll_expand(ll_attn) # ch=dim=40

        # ---- HF route: shrink + subband/channel scale ----
        hf = torch.stack([lh, hl, hh], dim=1)  # [B, 3, C, H/2, W/2]
        #print(hf.shape)  #torch.Size([8, 3, 40, 64, 64])
        tau = F.softplus(self.hf_tau_raw).to(dtype=hf.dtype, device=hf.device) #softplus(x)=ln(1+e^x),relu的平滑>0
        hf_shrunk = soft_shrink_wavelet(hf, tau) #torch.Size([8, 3, 40, 64, 64])
        #print(hf_shrunk.shape)
        scale = 1.0 + self.hf_scale * torch.tanh(self.hf_scale_raw).to(dtype=hf.dtype, device=hf.device)
        #print(scale.shape)  #torch.Size([1, 3, 40, 1, 1])
        hf_out = hf_shrunk * scale
        #hf_out = hf_shrunk * scale + hf * scale
        lh_out, hl_out, hh_out = hf_out[:, 0], hf_out[:, 1], hf_out[:, 2]

        # ---- inverse Haar reconstruction ----
        recon = haar_idwt2d(ll_out, lh_out, hl_out, hh_out, orig_h, orig_w)
        out = self.proj(recon)

        if return_diag:
            diag = {
                "ll_abs": ll.abs().mean().detach(),
                "hf_abs": hf.abs().mean().detach(),
                "hf_tau": tau.mean().detach(),
                "hf_scale": scale.mean().detach(),
                "gamma_abs": self.gamma.abs().mean().detach(),
            }
            return out, diag
        return out, ll_out

class _RetinexHaarOnlyBase(nn.Module):
    """
    Shared implementation for clean Retinex-Haar variants.

    Switches
    --------
    prior_mode:
        'img'   -> conv_in receives img only; no prior and no I2V.
        'haar2' -> conv_in receives [img, img*clamp(M_raw)] and U-Net uses illum_feat.

    output_base:
        'img'        -> enhanced = residual + img
        'raw_gain'   -> enhanced = residual + img + img*M_raw
        'clamp_gain' -> enhanced = residual + img + img*clamp(M_raw)

    smooth_return:
        'raw'   -> return M_raw as second output.
        'clamp' -> return clamp(M_raw) as second output.

    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        n_feat: int = 40,
        num_heads: int = 4,
        r: int = 16,
        attn_chunk_size: int = 4096,
        use_sdpa: bool = False,
        ffn_expansion: int = 2,
        cond_dim: int = 64,  # kept for config compatibility; unused
        clamp_output: bool = False,
        unet_level: int = 2,
        unet_blocks: Tuple[int, int, int] = (1, 2, 2),
        bottleneck_ratio: float = 0.5,
        prior_mode: Literal["img", "haar2"] = "img",
        output_base: Literal["img", "raw_gain", "clamp_gain"] = "raw_gain",
        smooth_return: Literal["raw", "clamp"] = "clamp",
    ):
        super().__init__()
        if in_channels != 3 or out_channels != 3:
            raise ValueError("Retinex-Haar variants expect RGB input/output.")
        if prior_mode not in ("img", "haar2"):
            raise ValueError(f"prior_mode must be 'img' or 'haar2', got {prior_mode}")
        if output_base not in ("img", "raw_gain", "clamp_gain"):
            raise ValueError(f"Invalid output_base: {output_base}")
        if smooth_return not in ("raw", "clamp"):
            raise ValueError(f"smooth_return must be 'raw' or 'clamp', got {smooth_return}")

        self.clamp_output = clamp_output
        self.prior_mode = prior_mode
        self.output_base = output_base
        self.smooth_return = smooth_return

        self.estimator = IlluminationEstimator3ch(n_feat=n_feat)

        conv_in_ch = 6 if prior_mode == "haar2" else 3
        self.conv_in = nn.Conv2d(conv_in_ch, n_feat, 3, 1, 1, bias=True)

        self.unet = UNetIFDHaarI2V(
            in_dim=n_feat,
            n_feat=n_feat,
            level=unet_level,
            num_blocks=tuple(unet_blocks),
            num_heads=num_heads,
            r=r,
            attn_chunk_size=attn_chunk_size,
            use_sdpa=use_sdpa,
            ffn_expansion=ffn_expansion,
            bottleneck_ratio=bottleneck_ratio,
        )
        self.conv_out = nn.Conv2d(n_feat, out_channels, 3, 1, 1, bias=True)

    def _make_prior(self, img: torch.Tensor, m_clamp: torch.Tensor) -> torch.Tensor:
        if self.prior_mode == "haar2":
            return torch.cat([img, img * m_clamp], dim=1)
        return img

    def _make_base(self, img: torch.Tensor, m_raw: torch.Tensor, m_clamp: torch.Tensor) -> torch.Tensor:
        if self.output_base == "raw_gain":
            return img + img * m_raw
        if self.output_base == "clamp_gain":
            return img + img * m_clamp
        return img

    def _second_output(self, m_raw: torch.Tensor, m_clamp: torch.Tensor) -> torch.Tensor:
        if self.smooth_return == "raw":
            return m_raw
        return m_clamp

    def forward(self, img: torch.Tensor):
        illum_feat, m_raw = self.estimator(img) #feat:40ch ; raw:3ch
        m_clamp = torch.clamp(m_raw, 0.0, 1.0)

        prior = self._make_prior(img, m_clamp)
        feat = self.conv_in(prior)

        # In Haar2 mode, keep I2V with estimator feature.
        # In img mode, this is a true No-prior/no-I2V Retinex-base diagnostic.
        i2v_feat = illum_feat if self.prior_mode == "haar2" else None
        unet_feat = self.unet(feat, illum_feat=i2v_feat)
        #unet_feat = self.unet(img*m_clamp+img, illum_feat=i2v_feat)
        residual = self.conv_out(unet_feat)

        base = self._make_base(img, m_raw, m_clamp)
        enhanced = base + residual
        if self.clamp_output:
            enhanced = torch.clamp(enhanced, 0.0, 1.0)

        second = self._second_output(m_raw, m_clamp)
        if self.smooth_return == "raw":
            # second is already m_raw, RawGainLoss can use it directly
            return enhanced, second
        # second is clamp(m_raw), attach m_raw as third output for RawGainLoss
        return enhanced, second, m_raw


class EXP4_5_Haar2_RetinexI(_RetinexHaarOnlyBase):
    """
    Clean Haar2 baseline:
    """
    def __init__(self, **kwargs):
        super().__init__(
            prior_mode="haar2",
            output_base="raw_gain",
            smooth_return="clamp",
            **kwargs,
        )


class EXP4_5_Haar2_RetinexI0(_RetinexHaarOnlyBase):
    """
    Haar2 with bounded output base:
        enhanced=residual + img + img*clamp(M_raw).
        return raw map
    """
    def __init__(self, **kwargs):
        super().__init__(
            prior_mode="haar2",
            output_base="raw_gain",
            smooth_return="raw",
            **kwargs,
        )


class RetinexHaarI0(_RetinexHaarOnlyBase):

    def __init__(self, **kwargs):
        super().__init__(
            prior_mode="img",
            output_base="raw_gain",
            smooth_return="raw",
            **kwargs,
        )


class RetinexHaarI(_RetinexHaarOnlyBase):
    """
    No prior/no I2V + raw gain base, return clamped map.
    Safer RetinexHaar diagnostic.
    """
    def __init__(self, **kwargs):
        super().__init__(
            prior_mode="img",
            output_base="raw_gain",
            smooth_return="clamp",
            **kwargs,
        )


# Compatibility aliases with explicit names. These are intentionally unique
# and do not include GainAux.
EXP4_5_Haar2_Clean_NoAux = EXP4_5_Haar2_RetinexI
EXP4_5_Haar2_ClampBase_NoAux = EXP4_5_Haar2_RetinexI0
RetinexHaarI0_Clean_NoAux = RetinexHaarI0
RetinexHaarI_Clean_NoAux = RetinexHaarI


def _self_test(device: str = "cpu") -> None:
    torch.manual_seed(123)
    classes = [
        EXP4_5_Haar2_RetinexI,
        EXP4_5_Haar2_RetinexI0,
        RetinexHaarI0,
        RetinexHaarI,
    ]
    x = torch.rand(2, 3, 33, 35, device=device)
    for cls in classes:
        model = cls(n_feat=16, num_heads=4, unet_blocks=(1, 1, 1)).to(device)
        y, second = model(x)
        assert y.shape == x.shape, (cls.__name__, y.shape, x.shape)
        assert second.shape == x.shape, (cls.__name__, second.shape, x.shape)
        loss = y.mean() + second.mean()
        loss.backward()
        print(f"[{cls.__name__}] passed")


if __name__ == "__main__":
    _self_test("cuda" if torch.cuda.is_available() else "cpu")
