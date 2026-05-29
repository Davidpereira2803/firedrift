import argparse
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from models import FireSpreadCNN
from wildfire_dataset import WildfireSpreadDataset, get_tfrecord_paths

# Collate batch dicsts into stacked tensors
def collate_fn(batch):
    return {
        'features': torch.stack([b['features'] for b in batch]),
        'spread_vector': torch.stack([b['spread_vector'] for b in batch]),
    }

# Return a deterministic subset of the dataset for quick experiments
def make_subset(dataset, subset_size, seed=42):
    if subset_size is None:
        return dataset
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    return Subset(dataset, indices[:min(subset_size, len(dataset))])

# Single epoch runner for training or validation, returning average loss
def run_epoch(model, loader, criterion, spread_mean, spread_std, optimizer, device, train=True):
    model.train(train)
    total_loss = 0.0

    with torch.set_grad_enabled(train):
        for batch in loader:
            x = batch['features'][:, 0:1].to(device)
            targets = batch['spread_vector'].to(device)

            pred = model(x)
            targets_norm = (targets - spread_mean) / spread_std
            loss = criterion(pred, targets_norm)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()

    return total_loss / max(1, len(loader))

# Main training loop, loading data, model, train loop and save the best checkpoint by val loss
def train_wildfire( archive_dir='archive', epochs=20, batch_size=32, lr=1e-4, weight_decay=1e-4, subset_size=None, flame_checkpoint=None, seed=42,
):
    # reproducibility seeds
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    # Device selection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    root_dir = Path(__file__).resolve().parents[1]
    archive_path = root_dir / archive_dir
    ckpt_dir = root_dir / 'checkpoints'
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / 'wildfire_spread.pth'

    print('\nLoading training data...')
    train_ds = WildfireSpreadDataset(
        get_tfrecord_paths(archive_path, 'train'), resize=(224, 224),
        augment=True)

    print('\nLoading eval data...')
    val_ds = WildfireSpreadDataset(
        get_tfrecord_paths(archive_path, 'eval'), resize=(224, 224),
        feature_stats=train_ds.feature_stats)

    # Extract spread normalization stats and feature stats
    spread_mean = torch.tensor(train_ds.spread_mean, dtype=torch.float32)
    spread_std = torch.tensor(train_ds.spread_std,  dtype=torch.float32)
    feature_stats = train_ds.feature_stats

    print(f'\nSpread mean: {spread_mean.numpy().round(3)}, '
          f'std: {spread_std.numpy().round(3)}')

    # Optionally use a subset of the training data for quick experiments
    train_ds = make_subset(train_ds, subset_size, seed)

    print(f'Train: {len(train_ds)} samples   Val: {len(val_ds)} samples\n')

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_fn)

    # Load FLAME checkpoint if available, otherwise initialize from ImageNet weights
    default_flame = str(ckpt_dir / 'flame_pretrained.pth')
    flame_ckpt = flame_checkpoint or default_flame

    if Path(flame_ckpt).exists():
        print(f'Loading FLAME backbone from {flame_ckpt}')
        model = FireSpreadCNN.from_flame_checkpoint(flame_ckpt, in_channels=1, num_outputs=2, device=str(device))
    else:
        print(f'No FLAME checkpoint at {flame_ckpt} — using ImageNet init')
        model = FireSpreadCNN(pretrained=True, in_channels=1, num_outputs=2).to(device)

    # Loss and device tensor
    criterion = nn.MSELoss()
    spread_mean_d = spread_mean.to(device)
    spread_std_d  = spread_std.to(device)
    best_val_loss = float('inf')

    # Optimizer with lower LR for backbone and higher LR for head, plus cosine annealing scheduler
    optimizer = torch.optim.Adam([
        {'params': model.backbone.parameters(), 'lr': lr / 10},
        {'params': model.head.parameters(), 'lr': lr},
    ], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f'Backbone lr: {lr / 10:.1e}   Head lr: {lr:.1e} '
          f'Weight decay: {weight_decay:.1e}\n')

    # Training loop with validation and checkpoint saving based on best val loss
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = run_epoch(model, train_loader, criterion, spread_mean_d, spread_std_d, optimizer, device, train=True)
        va_loss = run_epoch(model, val_loader,   criterion, spread_mean_d, spread_std_d, None, device, train=False)
        scheduler.step()

        print(f'Epoch {epoch:2d}/{epochs}  train {tr_loss:.4f}  val {va_loss:.4f}'
              f'  ({time.time() - t0:.1f}s)')

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'spread_mean': spread_mean,
                'spread_std': spread_std,
                'feature_stats': feature_stats,
                'in_channels': 1,
                'epochs': epoch,
                'batch_size': batch_size,
                'learning_rate': lr,
                'weight_decay': weight_decay,
            }, ckpt_path)
            print(f' -> saved (best val loss {best_val_loss:.4f})')

    print(f'\nDone. Best val loss: {best_val_loss:.4f}')
    print(f'Checkpoint: {ckpt_path}')

# CLI entry point for training
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive-dir', default='archive')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--subset-size', type=int, default=None)
    p.add_argument('--flame-checkpoint', default=None, help='path to flame_pretrained.pth')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    train_wildfire(
        archive_dir=args.archive_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        subset_size=args.subset_size,
        flame_checkpoint=args.flame_checkpoint,
        seed=args.seed,
    )
