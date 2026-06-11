from .losses import (L1Loss, MSELoss, PSNRLoss, CharbonnierLoss)
from .newloss import SmoothLoss, SSIMLoss, ColorLoss, GradientLoss, NoiseLoss, LowFreqColorLoss, RetinexIlluminationRegularizer, RawGainL1Loss

__all__ = [
    'L1Loss', 'MSELoss', 'PSNRLoss', 'CharbonnierLoss',
    'SmoothLoss', 'SSIMLoss', 'ColorLoss', 'GradientLoss', 'NoiseLoss', 'LowFreqColorLoss',
    'RetinexIlluminationRegularizer', 'RawGainL1Loss',
]
