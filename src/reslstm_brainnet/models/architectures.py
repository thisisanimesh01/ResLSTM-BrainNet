"""Model architectures for ResLSTM-BrainNet baseline and ablation comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

ModelType = Literal[
    "lightweight_cnn",
    "resnet50_cnn",
    "legacy_reslstm",
    "spatial_reslstm",
    "spatial_resbilstm",
]


@dataclass
class ModelConfig:
    model_type: ModelType = "spatial_reslstm"
    num_classes: int = 4
    pretrained: bool = True
    embed_dim: int = 256
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 1
    bidirectional: bool = False
    dropout: float = 0.3
    pooling: Literal["mean", "last"] = "mean"
    use_pos_embed: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _load_resnet50_backbone(pretrained: bool) -> nn.Module:
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    return resnet50(weights=weights)


class LightweightCNN(nn.Module):
    """Compact 4-block CNN trained from scratch as a non-pretrained baseline."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResNet50Classifier(nn.Module):
    """Standard ResNet50 with global average pooling and linear classification head."""

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        resnet = _load_resnet50_backbone(pretrained=pretrained)
        self.conv_backbone = nn.Sequential(*list(resnet.children())[:-2])  # (B, 2048, H', W')
        self.avgpool = resnet.avgpool  # AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(2048, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.conv_backbone(x)
        pooled = self.avgpool(feat_map)
        return self.classifier(pooled)


class LegacyModelBrain(nn.Module):
    """Historical ResNet50 + single-step LSTM architecture (seq_len=1)."""

    def __init__(
        self,
        lstm_hidden_size: int = 256,
        lstm_num_layers: int = 2,
        num_classes: int = 4,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        resnet = _load_resnet50_backbone(pretrained=pretrained)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])  # (B, 2048, 1, 1)
        self.fc_reduce = nn.Linear(2048, 512)
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
        )
        self.classifier = nn.Linear(lstm_hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        features = self.feature_extractor(x).view(batch_size, -1)
        features = self.fc_reduce(features).unsqueeze(1)  # (B, 1, 512)
        lstm_out, _ = self.lstm(features)
        return self.classifier(lstm_out[:, -1, :])


class SpatialResLSTM(nn.Module):
    """Improved ResNet50 + Spatial-Token LSTM/BiLSTM.

    Extracts the 7x7 convolutional feature map (for 224x224 input) before global
    average pooling, projects each spatial cell to `embed_dim`, flattens the
    2D grid in row-major order into a sequence of 49 spatial tokens, applies
    optional learnable spatial positional embeddings, and models spatial context
    with an LSTM or BiLSTM followed by sequence pooling and classification.

    Note: Spatial tokens represent 2D grid patches of a single MRI slice, NOT
    temporal or 3D volumetric MRI slices.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        embed_dim: int = 256,
        lstm_hidden_size: int = 128,
        lstm_num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.3,
        pooling: Literal["mean", "last"] = "mean",
        use_pos_embed: bool = True,
        max_spatial_tokens: int = 49,
    ) -> None:
        super().__init__()
        resnet = _load_resnet50_backbone(pretrained=pretrained)
        # Keep convolutional stages only; omit AdaptiveAvgPool2d and fc
        self.conv_backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.token_proj = nn.Sequential(
            nn.Conv2d(2048, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.use_pos_embed = use_pos_embed
        self.pos_embed: Optional[nn.Parameter] = (
            nn.Parameter(torch.zeros(1, max_spatial_tokens, embed_dim))
            if use_pos_embed
            else None
        )
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.token_dropout = nn.Dropout(dropout)
        lstm_dropout = dropout if lstm_num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=lstm_dropout,
        )
        self.pooling = pooling
        seq_out_dim = lstm_hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(seq_out_dim),
            nn.Dropout(dropout),
            nn.Linear(seq_out_dim, num_classes),
        )

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return projected spatial token sequence of shape (B, H*W, embed_dim)."""
        feat_map = self.conv_backbone(x)  # (B, 2048, H', W') -> (B, 2048, 7, 7) for 224x224
        proj = self.token_proj(feat_map)  # (B, embed_dim, H', W')
        b, c, h, w = proj.shape
        tokens = proj.flatten(2).transpose(1, 2)  # (B, H'*W', embed_dim) row-major
        if self.pos_embed is not None and tokens.size(1) == self.pos_embed.size(1):
            tokens = tokens + self.pos_embed
        return self.token_dropout(tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_tokens(x)
        lstm_out, _ = self.lstm(tokens)  # (B, N, seq_out_dim)
        if self.pooling == "mean":
            pooled = lstm_out.mean(dim=1)
        elif self.pooling == "last":
            pooled = lstm_out[:, -1, :]
        else:
            raise ValueError(f"Unsupported pooling: {self.pooling!r}")
        return self.head(pooled)


def build_model(cfg: ModelConfig) -> nn.Module:
    """Instantiate a model from ModelConfig."""
    if cfg.model_type == "lightweight_cnn":
        return LightweightCNN(num_classes=cfg.num_classes, dropout=cfg.dropout)
    if cfg.model_type == "resnet50_cnn":
        return ResNet50Classifier(
            num_classes=cfg.num_classes,
            pretrained=cfg.pretrained,
            dropout=cfg.dropout,
        )
    if cfg.model_type == "legacy_reslstm":
        return LegacyModelBrain(
            lstm_hidden_size=cfg.lstm_hidden_size,
            lstm_num_layers=cfg.lstm_num_layers,
            num_classes=cfg.num_classes,
            pretrained=cfg.pretrained,
        )
    if cfg.model_type in ("spatial_reslstm", "spatial_resbilstm"):
        bidirectional = cfg.bidirectional or (cfg.model_type == "spatial_resbilstm")
        return SpatialResLSTM(
            num_classes=cfg.num_classes,
            pretrained=cfg.pretrained,
            embed_dim=cfg.embed_dim,
            lstm_hidden_size=cfg.lstm_hidden_size,
            lstm_num_layers=cfg.lstm_num_layers,
            bidirectional=bidirectional,
            dropout=cfg.dropout,
            pooling=cfg.pooling,
            use_pos_embed=cfg.use_pos_embed,
        )
    raise ValueError(f"Unknown model_type: {cfg.model_type!r}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze the ResNet50 backbone parameters if present."""
    for attr in ("conv_backbone", "feature_extractor"):
        backbone = getattr(model, attr, None)
        if isinstance(backbone, nn.Module):
            for param in backbone.parameters():
                param.requires_grad = trainable
