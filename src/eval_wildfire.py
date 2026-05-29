import argparse
import csv
import math
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models import FireSpreadCNN
from wildfire_dataset import WildfireSpreadDataset, get_tfrecord_paths

# Collate batch dicts into stacked tensors for features, spread_vector, and centroid
def collate_fn(batch):
    return {
        'features': torch.stack([b['features'] for b in batch]),
        'spread_vector': torch.stack([b['spread_vector'] for b in batch]),
        'centroid': torch.stack([b['centroid'] for b in batch]),
    }

# Absolute angular difference in degreees between two angles a and b (in radians)
def angle_diff_deg(a, b):
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(math.degrees(d))

# Main evaluation function: loads model checkpoint, runs inference on test set, computes metrics, and saves results
def evaluate_wildfire(
    checkpoint_path=None,
    archive_dir='archive',
    split='test',
    batch_size=32,
    max_visuals=50,
    angle_threshold_deg=15.0,
    device=None,
):
    # Select device
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f'Using device: {device}')

    root_dir = Path(__file__).resolve().parents[1]
    if checkpoint_path is None:
        checkpoint_path = str(root_dir / 'checkpoints' / 'wildfire_spread.pth')

    # Load checkpoint and normalization stats
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    spread_mean  = ckpt['spread_mean'].to(device)
    spread_std   = ckpt['spread_std'].to(device)
    feature_stats = ckpt.get('feature_stats', None)

    print(f'\nLoading {split} data...')
    archive_path = root_dir / archive_dir
    paths = get_tfrecord_paths(archive_path, split)
    if not paths:
        raise FileNotFoundError(
            f"No TFRecord files found for split '{split}' in {archive_path}. "
            "Try --split eval")
    
    # Prepare dataset and dataloader
    test_ds = WildfireSpreadDataset(paths, resize=(224, 224), feature_stats=feature_stats)
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    # Build and load model
    in_channels = ckpt.get('in_channels', 1)
    model = FireSpreadCNN(pretrained=False, in_channels=in_channels, num_outputs=2).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Create output directories and CSV path
    vis_dir     = root_dir / 'eval_vis_wildfire'
    results_dir = root_dir / 'eval_results'
    vis_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / 'wildfire_predictions.csv'

    rows = []
    total_mse = 0.0
    total_l2  = 0.0
    total_n   = 0
    base_mse = 0.0
    base_l2  = 0.0
    base_ang_errs: list[float] = []

    saved_vis = 0
    sample_idx = 0

    mean_pred_np = spread_mean.cpu().numpy()

    # Run inference on dataset without gradien tracking
    with torch.no_grad():
        for batch in loader:
            x       = batch['features'][:, 0:1].to(device)
            targets = batch['spread_vector'].to(device)
            cents   = batch['centroid'].numpy()

            preds = model(x) * spread_std + spread_mean

            B = targets.size(0)
            total_mse += nn.functional.mse_loss(preds, targets, reduction='sum').item()
            total_l2  += torch.norm(preds - targets, dim=1).sum().item()
            total_n   += B

            mean_batch = spread_mean.unsqueeze(0).expand(B, -1)
            base_mse  += nn.functional.mse_loss(mean_batch, targets, reduction='sum').item()
            base_l2   += torch.norm(mean_batch - targets, dim=1).sum().item()

            preds_np   = preds.cpu().numpy()
            targets_np = targets.cpu().numpy()

            # Per-sample metrics and visualization
            for i in range(B):
                dx_p, dy_p = float(preds_np[i, 0]),   float(preds_np[i, 1])
                dx_t, dy_t = float(targets_np[i, 0]), float(targets_np[i, 1])
                l2      = math.hypot(dx_p - dx_t, dy_p - dy_t)
                ang_err = angle_diff_deg(math.atan2(dy_p, dx_p), math.atan2(dy_t, dx_t))

                if math.hypot(dx_t, dy_t) > 1e-3:
                    base_ang_errs.append(
                        angle_diff_deg(math.atan2(mean_pred_np[1], mean_pred_np[0]), math.atan2(dy_t, dx_t)))

                rows.append({
                    'sample': sample_idx,
                    'dx_pred': dx_p,  'dy_pred': dy_p,
                    'dx_gt': dx_t,  'dy_gt': dy_t,
                    'mag_pred': math.hypot(dx_p, dy_p),
                    'mag_gt': math.hypot(dx_t, dy_t),
                    'ang_pred_deg': math.degrees(math.atan2(dy_p, dx_p)),
                    'ang_gt_deg': math.degrees(math.atan2(dy_t, dx_t)),
                    'ang_err_deg': ang_err,
                    'l2': l2,
                })

                # Save visualization for first few samples
                if saved_vis < max_visuals:
                    raw_feat  = test_ds.get_raw_features(sample_idx)
                    fire_mask = raw_feat[0]

                    DISPLAY = 224
                    scale   = DISPLAY / 64.0
                    gray    = cv2.resize(
                        (fire_mask * 255).astype(np.uint8),
                        (DISPLAY, DISPLAY), interpolation=cv2.INTER_NEAREST)
                    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

                    cx = int(round(float(cents[i, 0]) * scale))
                    cy = int(round(float(cents[i, 1]) * scale))
                    cv2.circle(vis, (cx, cy), 4, (0, 255, 255), -1)

                    gt_end = (int(round(cx + dx_t * scale)), int(round(cy + dy_t * scale)))
                    pr_end = (int(round(cx + dx_p * scale)), int(round(cy + dy_p * scale)))

                    h, w = vis.shape[:2]
                    ok, p1, p2 = cv2.clipLine((0, 0, w, h), (cx, cy), gt_end)
                    if ok:
                        cv2.arrowedLine(vis, p1, p2, (0, 255, 0), 2, tipLength=0.2)
                    ok, p1, p2 = cv2.clipLine((0, 0, w, h), (cx, cy), pr_end)
                    if ok:
                        cv2.arrowedLine(vis, p1, p2, (0, 0, 255), 2, tipLength=0.2)

                    cv2.putText(vis, f'ang={ang_err:.1f}d  L2={l2:.1f}px', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.imwrite(str(vis_dir / f'sample_{saved_vis:04d}.png'), vis)
                    saved_vis += 1

                sample_idx += 1

    # Compute average metrics and baseline comparisons
    avg_mse = total_mse / max(1, total_n)
    avg_l2  = total_l2  / max(1, total_n)

    valid_errs = [r['ang_err_deg'] for r in rows if r['mag_gt'] > 1e-3]
    mae_deg  = float(np.mean(valid_errs)) if valid_errs else float('nan')
    dir_acc  = (100.0 * sum(e <= angle_threshold_deg for e in valid_errs) / len(valid_errs)) if valid_errs else float('nan')

    base_avg_mse = base_mse / max(1, total_n)
    base_avg_l2  = base_l2  / max(1, total_n)
    base_mae_deg = float(np.mean(base_ang_errs)) if base_ang_errs else float('nan')
    base_dir_acc = (100.0 * sum(e <= angle_threshold_deg for e in base_ang_errs) / len(base_ang_errs)) if base_ang_errs else float('nan')
    rand_dir_acc = 100.0 * angle_threshold_deg / 180.0

    # Print results
    print(f'{"Metric":<28} {"Random":>6} {"Mean-pred":>9} {"Model":>6}')
    print(f'{"MSE (pixel²)":<28} {"—":>6} {base_avg_mse:>9.4f} {avg_mse:>6.4f}')
    print(f'{"Mean L2 error (px)":<28} {"—":>6} {base_avg_l2:>9.4f} {avg_l2:>6.4f}')
    print(f'{"MAE angle (deg)":<28} {"90.00":>6} {base_mae_deg:>9.2f} {mae_deg:>6.2f}')
    print(f'{"Dir. acc. (<=" + str(angle_threshold_deg) + "°)":<28} {rand_dir_acc:>5.1f}% {base_dir_acc:>8.2f}% {dir_acc:>5.2f}%')
    print(f'CSV:  {csv_path}')
    print(f'Vis:  {vis_dir}  ({saved_vis} images)')

    # Write detailed results to CSV
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

# CLI entry point for evaluation
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default=None,
                   help='path to wildfire_spread.pth')
    p.add_argument('--archive-dir', default='archive')
    p.add_argument('--split', default='test',
                   help='TFRecord split to evaluate on')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--max-visuals', type=int, default=50)
    p.add_argument('--angle-threshold', type=float, default=15.0)
    p.add_argument('--device', default=None)
    args = p.parse_args()

    evaluate_wildfire(
        checkpoint_path=args.checkpoint,
        archive_dir=args.archive_dir,
        split=args.split,
        batch_size=args.batch_size,
        max_visuals=args.max_visuals,
        angle_threshold_deg=args.angle_threshold,
        device=args.device,
    )
