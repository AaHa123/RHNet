import torch
import torch.nn as nn
import torch.nn.functional as F

import math


# ============================================================
# Basic Losses
# ============================================================

class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps ** 2))


def ssim_loss(pred, target, window_size=11, eps=1e-6):
    """
    Lightweight SSIM loss.
    pred, target: [B, 3, H, W], range [0, 1]
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=window_size // 2)
    mu_y = F.avg_pool2d(target, window_size, stride=1, padding=window_size // 2)

    sigma_x = F.avg_pool2d(pred * pred, window_size, stride=1, padding=window_size // 2) - mu_x ** 2
    sigma_y = F.avg_pool2d(target * target, window_size, stride=1, padding=window_size // 2) - mu_y ** 2
    sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=window_size // 2) - mu_x * mu_y

    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
        (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2) + eps
    )

    return 1.0 - ssim_map.mean()


def gradient_x(img):
    return img[:, :, :, 1:] - img[:, :, :, :-1]


def gradient_y(img):
    return img[:, :, 1:, :] - img[:, :, :-1, :]


def dark_weighted_gradient_loss(pred, target, dark_map, alpha=2.0):
    """
    Dark-region weighted gradient loss.

    pred:     [B, 3, H, W]
    target:   [B, 3, H, W]
    dark_map: [B, 1, H, W]
    """
    weight = 1.0 + alpha * dark_map

    pred_dx = gradient_x(pred)
    pred_dy = gradient_y(pred)

    target_dx = gradient_x(target)
    target_dy = gradient_y(target)

    weight_dx = weight[:, :, :, 1:]
    weight_dy = weight[:, :, 1:, :]

    loss_dx = torch.mean(weight_dx * torch.abs(pred_dx - target_dx))
    loss_dy = torch.mean(weight_dy * torch.abs(pred_dy - target_dy))

    return loss_dx + loss_dy


def edge_aware_illumination_smooth_loss(illum, img, gamma=10.0):
    """
    Edge-aware smoothness for illumination map.

    illum: [B, 1, H, W]
    img:   [B, 3, H, W]
    """
    illum_dx = torch.abs(gradient_x(illum))
    illum_dy = torch.abs(gradient_y(illum))

    gray = img.mean(dim=1, keepdim=True)
    img_dx = torch.abs(gradient_x(gray))
    img_dy = torch.abs(gradient_y(gray))

    weight_x = torch.exp(-gamma * img_dx)
    weight_y = torch.exp(-gamma * img_dy)

    return torch.mean(illum_dx * weight_x) + torch.mean(illum_dy * weight_y)


def low_frequency_color_loss(pred, target, eps=1e-6):
    """
    Normalized low-frequency color loss.
    Reduce color shift.

    pred, target: [B, 3, H, W]
    """
    pred_lf = F.avg_pool2d(pred, kernel_size=3, stride=1, padding=1)
    target_lf = F.avg_pool2d(target, kernel_size=3, stride=1, padding=1)

    pred_sum = pred_lf.sum(dim=1, keepdim=True) + eps
    target_sum = target_lf.sum(dim=1, keepdim=True) + eps

    pred_ratio = pred_lf / pred_sum
    target_ratio = target_lf / target_sum

    return F.l1_loss(pred_ratio, target_ratio)


def laplacian_filter(img):
    """
    img: [B, C, H, W]
    """
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0, 1.0, 0.0]],
        device=img.device,
        dtype=img.dtype
    )
    kernel = kernel.view(1, 1, 3, 3).repeat(img.shape[1], 1, 1, 1)
    return F.conv2d(img, kernel, padding=1, groups=img.shape[1])


def dark_noise_loss(pred, target, dark_map):
    """
    Suppress wrong high-frequency noise in dark regions.

    pred:     [B, 3, H, W]
    target:   [B, 3, H, W]
    dark_map: [B, 1, H, W]
    """
    pred_lap = laplacian_filter(pred)
    target_lap = laplacian_filter(target)

    return torch.mean(dark_map * torch.abs(pred_lap - target_lap))



# ============================================================
# Individual Loss Classes (config-driven ablation)
# ============================================================

class SSIMLoss(nn.Module):
    """Structural similarity loss."""
    def __init__(self, loss_weight=1.0, window_size=11):
        super().__init__()
        self.loss_weight = loss_weight
        self.window_size = window_size

    def forward(self, pred, target, **kwargs):
        return self.loss_weight * ssim_loss(pred, target, self.window_size)


class ColorLoss(nn.Module):
    """Normalized low-frequency color loss to reduce color shift."""
    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred, target, **kwargs):
        return self.loss_weight * low_frequency_color_loss(pred, target)


class GradientLoss(nn.Module):
    """Dark-region weighted gradient loss. Needs illum to compute dark_map."""
    def __init__(self, loss_weight=1.0, alpha=2.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha

    def forward(self, pred, target, illum=None, **kwargs):
        dark_map = 1.0 - illum if illum is not None else torch.zeros_like(pred[:, :1])
        return self.loss_weight * dark_weighted_gradient_loss(pred, target, dark_map, self.alpha)


class NoiseLoss(nn.Module):
    """Suppress wrong high-frequency noise in dark regions. Needs illum."""
    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred, target, illum=None, **kwargs):
        dark_map = 1.0 - illum if illum is not None else torch.zeros_like(pred[:, :1])
        return self.loss_weight * dark_noise_loss(pred, target, dark_map)


class LowFreqColorLoss(nn.Module):
    """
    Low-frequency color loss.
    LPF → chroma normalization → L1.
    Large kernel captures coarse color structure.
    """
    def __init__(self, loss_weight=0.01, kernel_size=15, eps=1e-3):
        super().__init__()
        self.loss_weight = loss_weight
        self.kernel_size = kernel_size
        self.eps = eps

    def lpf(self, x):
        return F.avg_pool2d(
            x, kernel_size=self.kernel_size, stride=1,
            padding=self.kernel_size // 2, count_include_pad=False)

    def chroma(self, x):
        x = torch.clamp(x, 0.0, 1.0)
        x_lf = self.lpf(x)
        denom = x_lf.sum(dim=1, keepdim=True) + self.eps
        return x_lf / denom

    def forward(self, pred, target):
        pred_c = self.chroma(pred)
        target_c = self.chroma(target)
        return self.loss_weight * F.l1_loss(pred_c, target_c)


# ============================================================
# SmoothLoss — Edge-aware illumination smoothness (class wrapper)
# ============================================================

class SmoothLoss(nn.Module):
    """
    Edge-aware illumination smoothness loss.

    Designed to work with the config-driven training pipeline:
        smooth_opt:
          type: SmoothLoss
          loss_weight: 0.05

    Forward: (illum, low_img) -> scalar loss
        illum:   [B, 1, H, W] illumination map
        low_img: [B, 3, H, W] low-light input image
    """
    def __init__(self, loss_weight=0.05, gamma=10.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.gamma = gamma

    def forward(self, illum, low_img):
        return self.loss_weight * edge_aware_illumination_smooth_loss(illum, low_img, self.gamma)


# ============================================================
# RetinexPhysicsLoss — Retinex-inspired illumination regularization
# ============================================================

class RetinexIlluminationRegularizer(nn.Module):
    """
    Retinex-inspired illumination regularization.

    Components:
        L_under:   one-sided I >= max(S_c) physical constraint
        L_anchor:  weak anchor to blur(max_c(img)) to prevent I->1 collapse
        L_smooth:  edge-aware smoothness weighted by input image gradient

    Usage:
        reg = RetinexIlluminationRegularizer(
            smooth_weight=0.03, under_weight=0.02, anchor_weight=0.01)
        loss, log_dict = reg(illum, lq_img)
    """
    def __init__(
        self,
        smooth_weight=0.03,
        under_weight=0.02,
        anchor_weight=0.01,
        lambda_grad=10.0,
        blur_ks=15,
    ):
        super().__init__()
        self.smooth_weight = smooth_weight
        self.under_weight = under_weight
        self.anchor_weight = anchor_weight
        self.lambda_grad = lambda_grad
        self.blur_ks = blur_ks

    def _gradient(self, x):
        grad_y = x[:, :, 1:, :] - x[:, :, :-1, :]
        grad_x = x[:, :, :, 1:] - x[:, :, :, :-1]
        return grad_y, grad_x

    def _blur(self, x):
        return F.avg_pool2d(
            x, kernel_size=self.blur_ks, stride=1,
            padding=self.blur_ks // 2)

    def forward(self, illum, img):
        # Safety: reduce 3ch illum to 1ch if needed (should be I_base)
        if illum.shape[1] == 3:
            illum = illum.mean(dim=1, keepdim=True)

        img_max = img.max(dim=1, keepdim=True)[0]
        img_gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]

        # 1. One-sided physical lower-bound: I >= max_c S_c
        loss_under = F.relu(img_max - illum).mean()

        # 2. Weak smooth max-RGB anchor to prevent I -> 1 collapse
        anchor = self._blur(img_max).detach()
        loss_anchor = F.l1_loss(illum, anchor)

        # 3. Edge-aware smoothness
        grad_i_y, grad_i_x = self._gradient(illum)
        grad_s_y, grad_s_x = self._gradient(img_gray)

        weight_y = torch.exp(-self.lambda_grad * grad_s_y.abs())
        weight_x = torch.exp(-self.lambda_grad * grad_s_x.abs())

        loss_smooth = (weight_y * grad_i_y.abs()).mean() + \
                      (weight_x * grad_i_x.abs()).mean()

        total = (
            self.under_weight * loss_under
            + self.anchor_weight * loss_anchor
            + self.smooth_weight * loss_smooth
        )

        return total, {
            "loss_under": loss_under.detach(),
            "loss_anchor": loss_anchor.detach(),
            "loss_smooth_illum": loss_smooth.detach(),
        }


# ============================================================
# Final Paired Loss for FDRetinexFormerV8
# ============================================================

class FDRetinexFormerLoss(nn.Module):
    """
    Paired training loss for FDRetinexFormerV8.

    model output:
        enhanced, illum = model(low)

    usage:
        loss, loss_dict = criterion(enhanced, gt, illum, low)
    """
    def __init__(
        self,
        lambda_char=1.0,
        lambda_ssim=0.2,
        lambda_grad=0.1,
        lambda_illum=0.05,
        lambda_color=0.05,
    ):
        super().__init__()
        self.charbonnier = CharbonnierLoss()

        self.lambda_char = lambda_char
        self.lambda_ssim = lambda_ssim
        self.lambda_grad = lambda_grad
        self.lambda_illum = lambda_illum
        self.lambda_color = lambda_color

    def forward(self, pred, target, illum, low_img):
        """
        pred:    enhanced image, [B, 3, H, W]
        target:  normal-light GT, [B, 3, H, W]
        illum:   illumination map, [B, 1, H, W]
        low_img: low-light input, [B, 3, H, W]
        """
        pred = torch.clamp(pred, 0.0, 1.0)
        target = torch.clamp(target, 0.0, 1.0)
        illum = torch.clamp(illum, 0.0, 1.0)

        dark_map = 1.0 - illum

        loss_char = self.charbonnier(pred, target)
        loss_ssim = ssim_loss(pred, target)
        loss_grad = dark_weighted_gradient_loss(pred, target, dark_map)
        loss_illum = edge_aware_illumination_smooth_loss(illum, low_img)
        loss_color = low_frequency_color_loss(pred, target)

        total = (
            self.lambda_char * loss_char
            + self.lambda_ssim * loss_ssim
            + self.lambda_grad * loss_grad
            + self.lambda_illum * loss_illum
            + self.lambda_color * loss_color
        )

        loss_dict = {
            "total": total.detach(),
            "char": loss_char.detach(),
            "ssim": loss_ssim.detach(),
            "grad": loss_grad.detach(),
            "illum": loss_illum.detach(),
            "color": loss_color.detach(),
        }

        return total, loss_dict


class RawGainL1Loss(nn.Module):
    """
    L1 supervision for raw gain/correction map (pre-clamp).

    illum0: raw estimator output, [B,3,H,W] or [B,1,H,W]
    lq/gt:  [B,3,H,W], range [0,1]
    """
    def __init__(
        self,
        loss_weight=1.0,
        kernel_size=15,
        eps=1e-3,
        gain_max=2.0794415416798357,  # log(8)
        use_luma=False,
    ):
        super().__init__()
        self.loss_weight = loss_weight
        self.kernel_size = kernel_size
        self.eps = eps
        self.gain_max = gain_max
        self.use_luma = use_luma

    def _luma(self, img):
        return 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]

    def forward(self, illum0, lq, gt, **kwargs):
        if self.use_luma:
            lq_base = self._luma(lq)
            gt_base = self._luma(gt)
        else:
            lq_base = lq
            gt_base = gt

        k = self.kernel_size
        x_lf = F.avg_pool2d(
            lq_base, k, stride=1, padding=k // 2, count_include_pad=False
        )
        y_lf = F.avg_pool2d(
            gt_base, k, stride=1, padding=k // 2, count_include_pad=False
        )

        log_gain_gt = torch.log(y_lf + self.eps) - torch.log(x_lf + self.eps)
        log_gain_gt = torch.clamp(log_gain_gt, -self.gain_max, self.gain_max)

        gain_res_gt = torch.exp(log_gain_gt) - 1.0

        if illum0.shape[-2:] != gain_res_gt.shape[-2:]:
            gain_res_gt = F.interpolate(
                gain_res_gt,
                size=illum0.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        if illum0.shape[1] != gain_res_gt.shape[1]:
            if illum0.shape[1] == 1:
                gain_res_gt = gain_res_gt.mean(dim=1, keepdim=True)
            elif illum0.shape[1] == 3 and gain_res_gt.shape[1] == 1:
                gain_res_gt = gain_res_gt.expand(-1, 3, -1, -1)
            else:
                raise ValueError(
                    f"Cannot match channels: illum0={illum0.shape}, target={gain_res_gt.shape}"
                )

        return self.loss_weight * F.l1_loss(illum0, gain_res_gt)