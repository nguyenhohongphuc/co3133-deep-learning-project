"""Model image-only cho A3: ResNet của torchvision, thay lớp fc bằng Dropout + Linear.

Trả về đúng đối tượng ResNet của torchvision (không bọc thêm lớp nào), nên tên trọng số giữ nguyên
(conv1.weight, ..., fc.1.weight) và checkpoint image-only cũ load được với strict=True.
Model nhận tensor ảnh [B, 3, 224, 224] và trả logits [B, num_classes].
"""
from torch import nn
from torchvision import models

BACKBONES = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
}


def build_image_model(backbone="resnet50", num_classes=12, dropout=0.2, pretrained=True):
    """pretrained=True: trọng số ImageNet mặc định của torchvision (ResNet-50: IMAGENET1K_V2)."""
    if backbone not in BACKBONES:
        raise ValueError(f"backbone phải là một trong {sorted(BACKBONES)}, nhận được {backbone!r}")
    factory, weights = BACKBONES[backbone]
    model = factory(weights=weights if pretrained else None)
    dim = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))
    return model
