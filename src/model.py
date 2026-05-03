import torch
import torch.nn as nn
import timm


class CrossAttentionFusion(nn.Module):
    def __init__(self, cnn_dim: int, vit_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.proj_q = nn.Linear(cnn_dim, vit_dim)
        self.proj_k = nn.Linear(vit_dim, vit_dim)
        self.proj_v = nn.Linear(vit_dim, vit_dim)
        self.attn = nn.MultiheadAttention(vit_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(vit_dim)
        self.proj_out = nn.Linear(vit_dim, vit_dim)

    def forward(self, cnn_feat: torch.Tensor, vit_feat: torch.Tensor) -> torch.Tensor:
        q = self.proj_q(cnn_feat).unsqueeze(1)
        k = self.proj_k(vit_feat).unsqueeze(1)
        v = self.proj_v(vit_feat).unsqueeze(1)
        attn_out, _ = self.attn(q, k, v)
        attn_out = attn_out.squeeze(1)
        return self.norm(self.proj_out(attn_out) + vit_feat)


class AlzheimerHybridClassifier(nn.Module):
    def __init__(self, num_classes: int = 4, dropout: float = 0.4):
        super().__init__()
        # CNN branch — local hippocampal texture features
        self.cnn = timm.create_model("resnet34", pretrained=True, num_classes=0)
        cnn_dim = self.cnn.num_features

        # ViT branch — global structural context
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
        vit_dim = self.vit.num_features

        # Cross-attention fusion: CNN queries ViT for global context
        self.fusion = CrossAttentionFusion(cnn_dim, vit_dim, num_heads=8)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(vit_dim + cnn_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cnn_feat = self.cnn(x)
        vit_feat = self.vit(x)
        fused = self.fusion(cnn_feat, vit_feat)
        combined = torch.cat([cnn_feat, fused], dim=1)
        return self.classifier(combined)
