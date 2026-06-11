import inspect
import torch
from collections import OrderedDict

from basicsr.models.image_restoration_model import ImageCleanModel
from basicsr.utils import get_root_logger
from torch.cuda.amp import autocast


class FDRetinexModel(ImageCleanModel):
    """
    Custom model for FDRetinexFormerV8 with flexible loss support.

    The network returns (enhanced, illum), so we:
    1. Unpack the tuple in optimize_parameters and test paths.
    2. Support smooth_opt (illumination smoothness, uses illum + low_img).
    3. Support extra_losses (additional pred-vs-gt losses from config).

    Config example:
        train:
          pixel_opt:
            type: CharbonnierLoss
            loss_weight: 1.0
          extra_losses:
            psnr:
              type: PSNRLoss
              loss_weight: 0.1
          smooth_opt:
            type: SmoothLoss
            loss_weight: 0.05
    """

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']

        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(
                f'Use Exponential Moving Average with decay: {self.ema_decay}')
            from basicsr.models.archs import define_network
            self.net_g_ema = define_network(self.opt['network_g']).to(
                self.device)
            load_path = self.opt['path'].get('pretrain_network_g', None)
            if load_path is not None:
                self.load_network(self.net_g_ema, load_path,
                                  self.opt['path'].get('strict_load_g',
                                                       True), 'params_ema')
            else:
                self.model_ema(0)
            self.net_g_ema.eval()

        # --- Reconstruction loss (pred vs gt) ---
        import importlib
        loss_module = importlib.import_module('basicsr.models.losses')

        if train_opt.get('pixel_opt'):
            pixel_cfg = train_opt['pixel_opt'].copy()
            pixel_type = pixel_cfg.pop('type')
            cri_cls = getattr(loss_module, pixel_type)
            self.cri_pix = cri_cls(**pixel_cfg).to(self.device)
        else:
            raise ValueError('pixel_opt is required.')

        # --- Extra reconstruction losses (pred vs gt) ---
        self.cri_extra = []
        self.extra_loss_names = []
        self.extra_losses_use_illum = []  # whether each loss accepts illum=
        for name, cfg in train_opt.get('extra_losses', {}).items():
            cfg = cfg.copy()
            ltype = cfg.pop('type')
            cri_cls = getattr(loss_module, ltype)
            cri = cri_cls(**cfg).to(self.device)
            self.cri_extra.append(cri)
            self.extra_loss_names.append(name)
            # Check if forward accepts 'illum' or **kwargs
            sig = inspect.signature(cri.forward)
            self.extra_losses_use_illum.append(
                'illum' in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )

        # --- Illumination smoothness loss (illum vs low_img) ---
        if train_opt.get('smooth_opt'):
            smooth_cfg = train_opt['smooth_opt'].copy()
            smooth_type = smooth_cfg.pop('type')
            cri_cls = getattr(loss_module, smooth_type)
            self.cri_smooth = cri_cls(**smooth_cfg).to(self.device)
        else:
            self.cri_smooth = None

        # --- Retinex physics illumination regularizer (optional) ---
        if train_opt.get('illum_reg_opt'):
            reg_cfg = train_opt['illum_reg_opt'].copy()
            cri_cls = getattr(loss_module, 'RetinexIlluminationRegularizer')
            self.illum_reg = cri_cls(**reg_cfg).to(self.device)
        else:
            self.illum_reg = None

        # --- Raw gain supervision (optional, for Haar RetinexOnly variants) ---
        if train_opt.get('raw_gain_opt'):
            rg_cfg = train_opt['raw_gain_opt'].copy()
            rg_cfg.pop('type', None)
            cri_cls = getattr(loss_module, 'RawGainL1Loss')
            self.cri_raw_gain = cri_cls(**rg_cfg).to(self.device)
        else:
            self.cri_raw_gain = None

        # --- Optimizer & scheduler ---
        self.setup_optimizers()
        self.setup_schedulers()

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()

        with autocast(enabled=self.use_amp):
            outs = self.net_g(self.lq)
            # Support both 2-tuple (enhanced, illum) and 3-tuple (enhanced, illum, m_raw)
            if isinstance(outs, (tuple, list)) and len(outs) >= 3:
                enhanced, illum, m_raw = outs[:3]
            else:
                enhanced, illum = outs if isinstance(outs, (tuple, list)) else (outs, outs)
                m_raw = illum  # fallback: use clamped illum as raw (gradient may be limited)

            self.output = enhanced

            # Reconstruction loss
            l_pix = self.cri_pix(enhanced, self.gt)

            # Extra reconstruction losses (only pass illum= if loss accepts it)
            l_extra = 0.
            for use_illum, cri in zip(self.extra_losses_use_illum, self.cri_extra):
                if use_illum:
                    l_extra += cri(enhanced, self.gt, illum=illum)
                else:
                    l_extra += cri(enhanced, self.gt)

            # Illumination smoothness
            l_smooth = 0.
            if self.cri_smooth is not None:
                l_smooth = self.cri_smooth(illum, self.lq)

            # Retinex physics illumination regularization
            l_illum_reg = 0.
            reg_log = {}
            if self.illum_reg is not None:
                l_illum_reg, reg_log = self.illum_reg(illum, self.lq)

            # Raw gain supervision (on pre-clamp m_raw)
            l_raw_gain = 0.
            if self.cri_raw_gain is not None:
                l_raw_gain = self.cri_raw_gain(m_raw, self.lq, self.gt)

            total_loss = l_pix + l_extra + l_smooth + l_illum_reg + l_raw_gain

        self.amp_scaler.scale(total_loss).backward()
        self.amp_scaler.unscale_(self.optimizer_g)

        if self.opt['train']['use_grad_clip']:
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), 0.01)

        self.amp_scaler.step(self.optimizer_g)
        self.amp_scaler.update()

        # Logging
        log = OrderedDict()
        log['l_pix'] = l_pix.detach()
        if self.cri_extra:
            log['l_extra'] = l_extra.detach()
        if self.cri_smooth is not None:
            log['l_smooth'] = l_smooth.detach()
        if self.illum_reg is not None:
            log['l_illum_reg'] = l_illum_reg.detach()
            for k, v in reg_log.items():
                log[k] = v
        if self.cri_raw_gain is not None and isinstance(l_raw_gain, torch.Tensor):
            log['l_raw_gain'] = l_raw_gain.detach()
        self.log_dict = self.reduce_loss_dict(log)

        # I2V gamma logging (every print_freq iterations)
        if current_iter % self.opt['logger']['print_freq'] == 0:
            net_g = self.net_g.module if hasattr(self.net_g, "module") else self.net_g
            if hasattr(net_g, "get_gamma_dict"):
                gamma_dict = net_g.get_gamma_dict()
                for k, v in gamma_dict.items():
                    self.log_dict[k] = v

        # Gate diagnostics (every 500 iterations)
        if current_iter % 500 == 0 and hasattr(self.net_g, 'blocks'):
            logger = get_root_logger()
            for i, block in enumerate(self.net_g.blocks):
                attn = block.attn
                if hasattr(attn, 'gate_mean'):
                    logger.info(
                        f'[Gate] Block{i} '
                        f'mean:{attn.gate_mean:.3f} '
                        f'std:{attn.gate_std:.3f}'
                    )

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def nonpad_test(self, img=None):
        if img is None:
            img = self.lq
        net = self.net_g_ema if hasattr(self, 'net_g_ema') else self.net_g
        net.eval()
        with torch.no_grad():
            pred = net(img)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]  # take enhanced, discard illum
        self.output = pred
        if not hasattr(self, 'net_g_ema'):
            net.train()
