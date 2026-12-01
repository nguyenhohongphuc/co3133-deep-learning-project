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


# ----- Train theo giai đoạn (công thức "matched", giống nhánh ảnh của fusion) -----
# Chỉ dùng khi config có train.freeze_epochs; config image-only cũ không gọi tới phần này.
UNFREEZE = ("layer4",)


def configure_finetuning(model, open_layer4):
    """Đóng băng toàn bộ ResNet trừ head (fc); open_layer4=True thì mở thêm layer4 (stage cuối).

    Giống FusionClassifier.configure_finetuning với nhánh ảnh: conv1–layer3 đóng băng suốt quá trình.
    Ghi cờ lên model để set_train_mode giữ phần đóng băng ở chế độ eval.
    """
    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    if open_layer4:
        model.layer4.requires_grad_(True)
    model.staged_finetuning = True
    model.layer4_open = bool(open_layer4)
    return model


def set_train_mode(model, training):
    """model.train(training); với model đã configure_finetuning thì phần đóng băng để eval (BN giữ thống kê,
    dropout tắt), chỉ fc và layer4 (nếu đã mở) ở chế độ train, giống FusionClassifier.train().
    Model không qua configure_finetuning: chỉ gọi model.train(training), đúng như trước."""
    model.train(training)
    if training and getattr(model, "staged_finetuning", False):
        model.eval()
        model.fc.train()
        if model.layer4_open:
            model.layer4.train()
    return model
