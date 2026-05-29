import torch
import torch.nn as nn
import torchvision.models as models

# ResNet18 backbone with custom head to predict fire spread vectors
class FireSpreadCNN(nn.Module):
    # Build backbone and MLP head; adapt first conv layer if in_channels != 3
    def __init__(self, pretrained: bool = True, in_channels: int = 3,
                 num_outputs: int = 2):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)

        if in_channels != 3:
            self._adapt_first_conv(backbone, in_channels)

        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_outputs),
        )

    # Replace first conv layer to accept in_channels, initializing new channels with mean of pretrained weights
    @staticmethod
    def _adapt_first_conv(backbone: nn.Module, in_channels: int) -> None:
        old = backbone.conv1
        new = nn.Conv2d(in_channels, old.out_channels,
                        old.kernel_size, old.stride, old.padding, bias=False)
        with torch.no_grad():
            new.weight[:, 0:1] = old.weight.mean(dim=1, keepdim=True)
            if in_channels > 1:
                nn.init.kaiming_normal_(new.weight[:, 1:], mode='fan_out', nonlinearity='relu')
        backbone.conv1 = new

    # Create model and copy compatible FLAME checkpoint weights, adapting conv1 if needed
    @classmethod
    def from_flame_checkpoint(cls, checkpoint_path: str,
                              in_channels: int = 12,
                              num_outputs: int = 2,
                              device: str = 'cpu') -> 'FireSpreadCNN':
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        flame_state = ckpt['model_state_dict']

        model = cls(pretrained=False, in_channels=in_channels, num_outputs=num_outputs)
        model_state = model.state_dict()

        skipped = []
        for key, val in flame_state.items():
            if key not in model_state:
                skipped.append(key)
                continue

            if model_state[key].shape == val.shape:
                model_state[key] = val
            elif key == 'backbone.conv1.weight':
                new_w = torch.zeros_like(model_state[key])
                new_w[:, 0:1] = val.mean(dim=1, keepdim=True)
                if in_channels > 1:
                    nn.init.kaiming_normal_(new_w[:, 1:], mode='fan_out', nonlinearity='relu')
                model_state[key] = new_w
            else:
                skipped.append(key)

        model.load_state_dict(model_state)
        if skipped:
            print(f'from_flame_checkpoint: skipped {len(skipped)} keys '
                  f'(shape mismatch or absent): {skipped}')
        return model.to(device)

    # Forward pass through backbone and head to predict spread vector
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))
