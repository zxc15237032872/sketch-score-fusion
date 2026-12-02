import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


def get_resnet50_ssl_backbone(pretrained=True):
    print(f"[Backbone] Initializing ResNet50 (ImageNet Pretrained={pretrained})...")

    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet50(weights=weights)

    old_w = model.conv1.weight
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    with torch.no_grad():
        model.conv1.weight.copy_(old_w.mean(dim=1, keepdim=True))

    model.fc = nn.Identity()

    return model