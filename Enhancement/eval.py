"""
Unified model evaluation: PSNR, SSIM, LPIPS.

Usage:
    # Test a checkpoint on a dataset (same as test_from_dataset.py but with LPIPS)
    python Enhancement/eval.py --opt Options/Exp4_5_Haar2_RetinexOnly_L3_LOL_v1.yml \
        --weights experiments/Exp4_5_Haar2_RetinexOnly_L3_LOL_v1/best_psnr_xx.xx_xxxxx.pth \
        --dataset LOL_v1

    # Evaluate saved results directory against GT
    python Enhancement/eval.py --pred_dir results/my_exp/pred --gt_dir data/LOLv1/Test/target

    # Evaluate a single image
    python Enhancement/eval.py --pred path/to/pred.png --gt path/to/gt.png

Results are saved to eval_results/{exp_name}.csv
"""

import os, sys, csv, argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
from skimage.util import img_as_ubyte
from natsort import natsorted
from glob import glob

import torch

from Enhancement.utils import PSNR, calculate_ssim

# ============================================================
# LPIPS wrapper (lazy init)
# ============================================================
_lpips_net = None

def get_lpips(device='cuda'):
    global _lpips_net
    if _lpips_net is None:
        from lpips import LPIPS
        _lpips_net = LPIPS(net='alex').to(device).eval()
    return _lpips_net


def compute_lpips(pred_np, gt_np, device='cuda'):
    """
    pred_np, gt_np: [H, W, 3] float32 in [0,1]
    """
    net = get_lpips(device)
    p = torch.from_numpy(pred_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
    g = torch.from_numpy(gt_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
    with torch.no_grad():
        d = net(p, g)
    return d.item()


# ============================================================
# Image loading helpers
# ============================================================

def load_img(path):
    """Load RGB image as float32 [0,1]."""
    img = Image.open(path).convert('RGB')
    return np.array(img).astype(np.float32) / 255.0


def load_img_ubyte(path):
    """Load RGB image as uint8 [0,255]."""
    img = Image.open(path).convert('RGB')
    return np.array(img)


# ============================================================
# Core evaluation
# ============================================================

def eval_pair(pred, gt, compute_lpips_flag=True, device='cuda'):
    """
    pred, gt: [H, W, 3] float32 [0,1]
    Returns dict with psnr, ssim, lpips.
    """
    h, w = pred.shape[:2]
    gt = gt[:h, :w]  # crop to pred size if needed

    psnr_val = PSNR(pred, gt)
    ssim_val = calculate_ssim(img_as_ubyte(pred), img_as_ubyte(gt))

    result = {'psnr': psnr_val, 'ssim': ssim_val, 'lpips': -1.0}
    if compute_lpips_flag:
        result['lpips'] = compute_lpips(pred, gt, device)

    return result


def eval_directory(pred_dir, gt_dir, device='cuda'):
    """
    Evaluate all PNG files in pred_dir against gt_dir.
    Files are matched by filename (assumes same name in both dirs).
    """
    pred_files = natsorted(glob(os.path.join(pred_dir, '*.png')))
    gt_files = natsorted(glob(os.path.join(gt_dir, '*.png')))

    if len(pred_files) == 0:
        raise FileNotFoundError(f'No PNG files found in {pred_dir}')

    results = []
    for pf, gf in zip(pred_files, gt_files):
        pred = load_img(pf)
        gt = load_img(gf)
        r = eval_pair(pred, gt, device=device)
        r['file'] = os.path.basename(pf)
        results.append(r)
        print(f'  {r["file"]:20s}  PSNR={r["psnr"]:.4f}  SSIM={r["ssim"]:.4f}  LPIPS={r["lpips"]:.4f}')

    return results


# ============================================================
# Model-based evaluation (wraps test_from_dataset logic)
# ============================================================

def eval_model(opt_path, weights_path, dataset_name, device='cuda'):
    """
    Run full test pipeline with LPIPS.
    """
    from basicsr.utils.options import parse
    from basicsr.models import create_model
    import torch.nn as nn

    opt = parse(opt_path, is_train=False)
    opt['path']['pretrain_network_g'] = weights_path

    # Create model
    model = create_model(opt).net_g
    state = torch.load(weights_path, map_location=device)
    sd = state.get('params', state)
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    # Wrap to handle tuple output
    def fwd(x):
        out = model(x)
        return out[0] if isinstance(out, (tuple, list)) else out
    model.forward = fwd

    # Data
    from basicsr.data import create_dataloader, create_dataset
    dataset_opt = opt['datasets'].get('val', opt['datasets'].get('test'))
    if dataset_opt is None:
        raise ValueError('No val/test dataset found in config')
    dataset_opt['phase'] = 'val'
    dataset = create_dataset(dataset_opt)
    loader = create_dataloader(dataset, dataset_opt, num_gpu=1, dist=False, sampler=None)

    results = []
    for data in loader:
        lq = data['lq'].to(device)
        gt = data['gt'].to(device)
        with torch.no_grad():
            pred = fwd(lq)

        for b in range(pred.shape[0]):
            pred_np = pred[b].cpu().permute(1, 2, 0).numpy()
            gt_np = gt[b].cpu().permute(1, 2, 0).numpy()
            r = eval_pair(pred_np, gt_np, device=device)
            r['file'] = f'img_{len(results):04d}'
            results.append(r)
            print(f'  {r["file"]:20s}  PSNR={r["psnr"]:.4f}  SSIM={r["ssim"]:.4f}  LPIPS={r["lpips"]:.4f}')

    return results


# ============================================================
# Results saving
# ============================================================

def save_results(results, out_path, exp_name=''):
    """Save results to CSV and print summary."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    psnrs = [r['psnr'] for r in results]
    ssims = [r['ssim'] for r in results]
    lpips = [r['lpips'] for r in results if r['lpips'] >= 0]

    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['file', 'PSNR', 'SSIM', 'LPIPS'])
        for r in results:
            writer.writerow([
                r.get('file', ''),
                f"{r['psnr']:.4f}",
                f"{r['ssim']:.4f}",
                f"{r['lpips']:.4f}" if r['lpips'] >= 0 else 'N/A',
            ])
        writer.writerow([])
        writer.writerow(['Mean', f"{np.mean(psnrs):.4f}", f"{np.mean(ssims):.4f}",
                         f"{np.mean(lpips):.4f}" if lpips else 'N/A'])
        writer.writerow(['Std', f"{np.std(psnrs):.4f}", f"{np.std(ssims):.4f}",
                         f"{np.std(lpips):.4f}" if lpips else 'N/A'])

    print('\n' + '=' * 60)
    print(f'Results: {exp_name or os.path.basename(out_path)}')
    print('=' * 60)
    print(f'  PSNR: {np.mean(psnrs):.4f} ± {np.std(psnrs):.4f}')
    print(f'  SSIM: {np.mean(ssims):.4f} ± {np.std(ssims):.4f}')
    if lpips:
        print(f'  LPIPS: {np.mean(lpips):.4f} ± {np.std(lpips):.4f}')
    print(f'  Saved to: {out_path}')
    print('=' * 60)


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Evaluate model or results with PSNR/SSIM/LPIPS')
    parser.add_argument('--opt', type=str, default=None, help='Path to test YAML config')
    parser.add_argument('--weights', type=str, default=None, help='Path to model weights')
    parser.add_argument('--dataset', type=str, default='LOL_v1', help='Dataset name')
    parser.add_argument('--pred_dir', type=str, default=None, help='Directory with prediction images')
    parser.add_argument('--gt_dir', type=str, default=None, help='Directory with GT images')
    parser.add_argument('--pred', type=str, default=None, help='Single prediction image')
    parser.add_argument('--gt', type=str, default=None, help='Single GT image')
    parser.add_argument('--out', type=str, default=None, help='Output CSV path')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--no_lpips', action='store_true', help='Skip LPIPS computation')
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    results = []

    if args.pred_dir and args.gt_dir:
        print(f'Evaluating: {args.pred_dir} → {args.gt_dir}')
        results = eval_directory(args.pred_dir, args.gt_dir, device=device)

    elif args.pred and args.gt:
        # Single image mode
        print(f'Evaluating: {args.pred} vs {args.gt}')
        pred = load_img(args.pred)
        gt = load_img(args.gt)
        r = eval_pair(pred, gt, compute_lpips_flag=not args.no_lpips, device=device)
        r['file'] = os.path.basename(args.pred)
        results = [r]
        print(f'  PSNR={r["psnr"]:.4f}  SSIM={r["ssim"]:.4f}  LPIPS={r["lpips"]:.4f}')

    elif args.opt and args.weights:
        # Model test mode
        exp_name = os.path.splitext(os.path.basename(args.opt))[0]
        print(f'Testing model: {exp_name} ({args.weights})')
        results = eval_model(args.opt, args.weights, args.dataset, device=device)

    else:
        parser.print_help()
        print('\nError: provide --opt+--weights, or --pred_dir+--gt_dir, or --pred+--gt')
        sys.exit(1)

    if not results:
        print('No results to save.')
        return

    # Save
    _name = 'eval'
    if args.pred_dir:
        _name = os.path.basename(args.pred_dir.rstrip('/\\'))
    elif args.opt:
        _name = os.path.splitext(os.path.basename(args.opt))[0]

    out_path = args.out or f'eval_results/{_name}_{datetime.now().strftime("%m%d_%H%M")}.csv'
    save_results(results, out_path, exp_name=_name)


if __name__ == '__main__':
    main()
