"""ResNet50 (2048) + the team's mean-pooled DistilBERT (768)."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models
from transformers import DistilBertConfig, DistilBertModel

from .text_only import TextEncoder


class FusionClassifier(nn.Module):
    def __init__(self, model_name="distilbert/distilbert-base-uncased", *,
                 revision=None, image_weights="IMAGENET1K_V2", num_classes=12,
                 hidden_dim=256, dropout=0.2, text_config=None, text_encoder=None):
        super().__init__()
        weights = None if image_weights is None else models.ResNet50_Weights[image_weights]
        self.image_encoder = models.resnet50(weights=weights)
        self.image_dim = self.image_encoder.fc.in_features
        self.image_encoder.fc = nn.Identity()
        if text_encoder is not None:
            self.text_encoder = text_encoder
        elif text_config is not None:
            # Saved configuration + checkpoint weights: no Hub access at evaluation.
            backbone = DistilBertModel(DistilBertConfig.from_dict(text_config))
            self.text_encoder = TextEncoder(model_name, backbone=backbone)
        else:
            self.text_encoder = TextEncoder(model_name, revision=revision)
        self.text_dim = self.text_encoder.out_dim
        if self.text_dim != 768:
            raise ValueError(f"Expected the team's 768-dimensional DistilBERT, got {self.text_dim}")
        self.head = nn.Sequential(
            nn.Linear(self.image_dim + self.text_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes),
        )
        self._image_trainable = False
        self._text_trainable = 0
        self.configure_finetuning(False, 0)

    def encode_modalities(self, batch):
        image = self.image_encoder(batch["images"])
        text = self.text_encoder(batch["input_ids"], batch["attention_mask"])
        return image, text

    def forward(self, batch):
        image, text = self.encode_modalities(batch)
        return self.head(torch.cat((image, text), dim=-1))

    def configure_finetuning(self, image_layer4: bool, text_last: int):
        layers = self.text_encoder.bert.transformer.layer
        if not 0 <= text_last <= len(layers):
            raise ValueError(f"text_last must be between 0 and {len(layers)}")
        self.image_encoder.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        if image_layer4:
            self.image_encoder.layer4.requires_grad_(True)
        self.text_encoder.unfreeze_last(text_last)
        self._image_trainable = image_layer4
        self._text_trainable = text_last
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        # Frozen BN statistics and dropout stay fixed, including during head warm-up.
        self.image_encoder.eval()
        self.text_encoder.eval()
        if mode and self._image_trainable:
            self.image_encoder.layer4.train()
        if mode and self._text_trainable:
            for layer in self.text_encoder.bert.transformer.layer[-self._text_trainable:]:
                layer.train()
        return self


    def head_parameters(self):
        """Tham số train với lr_head (phần không thuộc encoder)."""
        return self.head.parameters()


GATES = ("scalar", "vector", "fixed")


class GatedFusionClassifier(FusionClassifier):
    """Improved fusion: gate học được trộn hai modality, có thêm hai đầu phân loại phụ.

    Encoder ảnh/title, configure_finetuning và train() giữ nguyên như FusionClassifier; chỉ thay head:
        p_img = Linear(2048→d)(h_img), p_txt = Linear(768→d)(h_txt)      chiếu về cùng d chiều (d = hidden_dim)
        aux_img = Linear(2048→12)(h_img), aux_txt = Linear(768→12)(h_txt)  hai đầu phụ trên embedding gốc
        conf = max softmax của từng đầu phụ, đã detach (loss fusion không kéo được đầu phụ)
        g = sigmoid(MLP([p_img; p_txt; conf_img; conf_txt]))   gate "scalar": [B,1]; "vector": [B,d]
        gate "fixed": g = 0.5 (không có MLP), vẫn giữ hai đầu phụ
        h = g*p_img + (1-g)*p_txt → GELU → Dropout → Linear(d→12)
    g là trọng số dành cho ảnh. Loss (tính trong fusion_engine.run_epoch):
        CE(fusion) + aux_weight * (CE(aux_img) + CE(aux_txt))
    Hai phép chiếu có 2048*d + 768*d trọng số, đúng bằng Linear(2816→d) của simple fusion.
    """

    def __init__(self, model_name="distilbert/distilbert-base-uncased", *, gate="scalar", gate_hidden=64,
                 num_classes=12, hidden_dim=256, dropout=0.2, **kwargs):
        if gate not in GATES:
            raise ValueError(f"gate phải thuộc {GATES}, nhận được {gate!r}")
        super().__init__(model_name, num_classes=num_classes, hidden_dim=hidden_dim, dropout=dropout, **kwargs)
        del self.head   # head concat của lớp cha không dùng
        self.gate_type = gate
        self.project_image = nn.Linear(self.image_dim, hidden_dim)
        self.project_text = nn.Linear(self.text_dim, hidden_dim)
        self.aux_image = nn.Linear(self.image_dim, num_classes)
        self.aux_text = nn.Linear(self.text_dim, num_classes)
        self.gate = None if gate == "fixed" else nn.Sequential(
            nn.Linear(2 * hidden_dim + 2, gate_hidden), nn.GELU(),
            nn.Linear(gate_hidden, 1 if gate == "scalar" else hidden_dim))
        self.classifier = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))

    def head_parameters(self):
        modules = [self.project_image, self.project_text, self.aux_image, self.aux_text, self.classifier]
        if self.gate is not None:
            modules.append(self.gate)
        return [p for m in modules for p in m.parameters()]

    def forward(self, batch):
        h_img, h_txt = self.encode_modalities(batch)
        p_img, p_txt = self.project_image(h_img), self.project_text(h_txt)
        aux_img, aux_txt = self.aux_image(h_img), self.aux_text(h_txt)
        if self.gate is None:
            g = p_img.new_full((p_img.shape[0], 1), 0.5)
        else:
            conf_img = aux_img.detach().float().softmax(-1).amax(-1, keepdim=True).to(p_img.dtype)
            conf_txt = aux_txt.detach().float().softmax(-1).amax(-1, keepdim=True).to(p_img.dtype)
            g = torch.sigmoid(self.gate(torch.cat((p_img, p_txt, conf_img, conf_txt), dim=-1)))
        h = g * p_img + (1 - g) * p_txt
        return {"logits": self.classifier(h), "aux_image": aux_img, "aux_text": aux_txt, "gate": g}


def build_fusion(cfg, *, pretrained=True, text_config=None):
    if not pretrained and text_config is None:
        raise ValueError("Offline construction requires an explicit saved text_config")
    m = cfg["model"]
    common = dict(revision=m.get("revision"), image_weights=m["image_weights"] if pretrained else None,
                  hidden_dim=m["hidden_dim"], dropout=m["dropout"], text_config=text_config)
    if m.get("fusion", "concat") == "gated":
        return GatedFusionClassifier(m["name"], gate=m["gate"], gate_hidden=m.get("gate_hidden", 64), **common)
    return FusionClassifier(m["name"], **common)
