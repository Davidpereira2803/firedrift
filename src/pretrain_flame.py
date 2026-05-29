import argparse
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from models import FireSpreadCNN

# ImageNet normalization stats for pretraining
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# Build train/val torchvision transforms
def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, val_tf

# Single training/validation epoch loop, returning average loss and accuracy
def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images = images.to(device)
            targets = (1 - labels).float().to(device)

            logits = model(images).squeeze(1)
            loss = criterion(logits, targets)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += ((logits.sigmoid() > 0.5).float() == targets).sum().item()
            total += images.size(0)

    return total_loss / total, 100.0 * correct / total

# Pretrain FLAME classifier on training/validation folders and save checkpoint with best val acc
def pretrain(epochs=20, batch_size=32, lr=1e-4, num_workers=4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    root_dir = Path(__file__).resolve().parents[1]
    ckpt_path = root_dir / 'checkpoints' / 'flame_pretrained.pth'
    ckpt_path.parent.mkdir(exist_ok=True)

    train_tf, val_tf = build_transforms()

    train_ds = ImageFolder(str(root_dir / 'data' / 'Training' / 'Training'), transform=train_tf)
    val_ds   = ImageFolder(str(root_dir / 'data' / 'Test' / 'Test'), transform=val_tf)

    print(f'Train: {len(train_ds)} images  classes: {train_ds.classes}')
    print(f'Val:   {len(val_ds)} images')

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    model = FireSpreadCNN(pretrained=True, in_channels=3, num_outputs=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion, None, device, train=False)
        scheduler.step()

        print(f'Epoch {epoch:2d}/{epochs}  '
              f'train {tr_loss:.4f} / {tr_acc:.1f}%  '
              f'val {va_loss:.4f} / {va_acc:.1f}%  '
              f'({time.time() - t0:.1f}s)')

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': va_acc,
                'epoch': epoch,
            }, ckpt_path)
            print(f'  -> checkpoint saved  (best val acc {best_val_acc:.1f}%)')

    print(f'\nPre-training done. Best val acc: {best_val_acc:.1f}%')
    print(f'Checkpoint: {ckpt_path}')

# CLI entry point for pretraining
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int,   default=20)
    p.add_argument('--batch-size', type=int,   default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--num-workers', type=int,   default=4)
    args = p.parse_args()

    pretrain(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
    )
