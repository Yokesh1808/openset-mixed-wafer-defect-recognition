import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, convnext_tiny, VisionTransformer


class WaferModel(nn.Module):
    """
    Unified wrapper around ResNet-18, ConvNeXt-Tiny, and ViT-Tiny adapted for
    dual-channel (2, 52, 52) wafer maps.
      - forward_features(x): raw backbone representation (B, D)
      - forward_proj(x): L2-normalized MLP projection (B, proj_dim) for SupCon
      - forward_logits(x) / forward(x): class logits (B, num_classes) for CE & Energy OOD
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        num_classes: int = 22,
        proj_dim: int = 128,
    ):
        super().__init__()
        self.backbone_name = backbone_name.lower()

        if self.backbone_name == "resnet18":
            net = resnet18(weights=None)
            # Replace 7x7 stride-2 stem + maxpool with 3x3 stride-1 stem for 52x52 maps
            net.conv1 = nn.Conv2d(2, 64, kernel_size=3, stride=1, padding=1, bias=False)
            net.maxpool = nn.Identity()
            feat_dim = net.fc.in_features  # 512
            net.fc = nn.Identity()
            self.encoder = net

        elif self.backbone_name == "convnext_tiny":
            net = convnext_tiny(weights=None)
            # Replace 4x4 stride-4 patchify stem with 2x2 stride-2 stem for 52x52 maps
            net.features[0][0] = nn.Conv2d(2, 96, kernel_size=2, stride=2)
            feat_dim = net.classifier[2].in_features  # 768
            net.classifier[2] = nn.Identity()
            self.encoder = net

        elif self.backbone_name == "vit_tiny":
            # 52 / 4 = 13x13 = 169 spatial patches + 1 CLS token
            net = VisionTransformer(
                image_size=52,
                patch_size=4,
                num_layers=6,
                num_heads=6,
                hidden_dim=192,
                mlp_dim=768,
                dropout=0.1,
                attention_dropout=0.1,
                num_classes=num_classes,
            )
            net.conv_proj = nn.Conv2d(2, 192, kernel_size=4, stride=4)
            feat_dim = 192
            net.heads = nn.Identity()
            self.encoder = net

        else:
            raise ValueError(
                f"Unknown backbone '{backbone_name}'. Choose from: resnet18, convnext_tiny, vit_tiny."
            )

        self.feat_dim = feat_dim

        # 2-layer projection head for Supervised Contrastive Learning (discarded at test time)
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, proj_dim),
        )

        # Linear classifier head for closed-set prediction & energy-based OOD scoring
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward_proj(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        z = self.projector(h)
        return F.normalize(z, dim=1)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_features(x)
        return self.classifier(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_logits(x)


def build_model(
    backbone_name: str = "resnet18",
    num_classes: int = 22,
    proj_dim: int = 128,
) -> WaferModel:
    return WaferModel(
        backbone_name=backbone_name,
        num_classes=num_classes,
        proj_dim=proj_dim,
    )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing WaferModel architectures on device: {device}\n")
    dummy_x = torch.randn(8, 2, 52, 52, device=device)

    for name in ["resnet18", "convnext_tiny", "vit_tiny"]:
        model = build_model(name, num_classes=22, proj_dim=128).to(device)
        feats = model.forward_features(dummy_x)
        proj = model.forward_proj(dummy_x)
        logits = model.forward_logits(dummy_x)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(
            f"{name:<15} | Params: {n_params:>5.2f}M | "
            f"Feat: {tuple(feats.shape)} | Proj: {tuple(proj.shape)} | Logits: {tuple(logits.shape)}"
        )