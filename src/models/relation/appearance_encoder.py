import torch
import torch.nn as nn
from loguru import logger
from functools import partial
from timm.models.vision_transformer import VisionTransformer


class AppearanceEncoder(nn.Module):
    def __init__(self, ckpt_path):
        super().__init__()

        self.output_dim = 768

        # HAP ViT-Base Encoder
        self.backbone = VisionTransformer(
            img_size=(256, 128),
            patch_size=16,
            in_chans=3,
            num_classes=0,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6)
        )

        # Load pretrained HAP weight
        self.load_pretrained(ckpt_path)

        # Freeze backbone
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def load_pretrained(self, ckpt_path):
        ckpt = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=True
        )

        state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))

        model_keys = self.backbone.state_dict().keys()

        encoder_weight = {}

        for key, value in state_dict.items():
            for prefix in ("module.", "encoder."):
                if key.startswith(prefix):
                    key = key[len(prefix):]

            if key in model_keys:
                encoder_weight[key] = value

        self.backbone.load_state_dict(encoder_weight, strict=True)
        logger.info("HAP pretrained encoder loaded")

    @torch.no_grad()
    def forward(self, crops, person_mask):
        """
        Args:
            crops:       [B, T, M, 3, 256, 128]
            person_mask: [B, T, M]

        Returns:
            features:    [B, T, M, 768]
        """

        B, T, M, C, H, W = crops.shape
        images = crops.reshape(-1, C, H, W)
        valid = person_mask.reshape(-1).bool()

        self.backbone.eval()

        if valid.any():
            # CLS + Patch Tokens
            tokens = self.backbone.forward_features(images[valid])

            person_features = tokens[:, 0]

            features = person_features.new_zeros(B * T * M, self.output_dim)
            features[valid] = person_features

        else:
            features = crops.new_zeros(B * T * M, self.output_dim)


        return features.reshape(B, T, M, self.output_dim)