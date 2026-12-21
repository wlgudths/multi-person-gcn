import torch
import torch.nn as nn
from .transformer_block import TransformerBlock

class PersonRelationTransformer(nn.Module):
    def __init__(self, input_mode="fusion", appearance_dim=768, dim=128, heads=4, depth=2):
        super().__init__()

        if input_mode not in ("bbox", "appearance", "fusion"):
            raise ValueError(f"Invalid input_mode: {input_mode}")

        self.input_mode = input_mode
        self.dim = dim

        # Person Token Embedding
        self.bbox_embedding = nn.Linear(4, dim)
        self.appearance_embedding = nn.Linear(appearance_dim, dim)

        self.input_norm = nn.LayerNorm(dim)

        # Spatial Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(dim=dim, heads=heads)
            for _ in range(depth)
        ])

    def forward(self, person_mask, bbox=None, appearance=None, visualize=False):
        """
        Args:
            person_mask: [B, T, M]
            bbox:        [B, T, M, 4]
            appearance:  [B, T, M, 768]

        Returns:
            person_features: [B, T, M, D]
        """

        mask = person_mask.bool()
        B, T, M = mask.shape

        embeddings = []

        # BBox Geometry Embedding
        if self.input_mode in ("bbox", "fusion"):
            if bbox is None:
                raise ValueError("BBox input is required")

            bbox = bbox.masked_fill(~mask.unsqueeze(-1), 0)
            embeddings.append(self.bbox_embedding(bbox))

        # Appearance Embedding
        if self.input_mode in ("appearance", "fusion"):
            if appearance is None:
                raise ValueError("Appearance input is required")

            appearance = appearance.masked_fill(~mask.unsqueeze(-1), 0)
            embeddings.append(self.appearance_embedding(appearance))

        # Person Token Fusion
        x = self.input_norm(torch.stack(embeddings).sum(dim=0))
        x = x.masked_fill(~mask.unsqueeze(-1), 0)

        # Spatial Relation
        x = x.reshape(B * T, M, self.dim)
        spatial_mask = mask.reshape(B * T, M)

        attention_maps = []
        intermediates = []

        for block in self.blocks:
            x, attention = block(x, spatial_mask, visualize)

            if visualize:
                attention_maps.append(attention.reshape(B, T, -1, M, M))
                intermediates.append(x.detach().reshape(B, T, M, self.dim))

        x = x.reshape(B, T, M, self.dim)

        return {
            "person_features": x,
            "attention_maps": attention_maps,
            "intermediates": intermediates,
            "person_mask": mask
        }


if __name__ == "__main__":
    B, T, M = 1, 2, 3

    bbox = torch.rand(B, T, M, 4)
    appearance = torch.randn(B, T, M, 768)
    person_mask = torch.tensor([[[True, True, False], [True, False, False]]])

    for mode in ("bbox", "appearance", "fusion"):

        model = PersonRelationTransformer(input_mode=mode)
        model.eval()

        with torch.no_grad():
            output = model(
                person_mask=person_mask,
                bbox=bbox,
                appearance=appearance,
                visualize=True
            )

        features = output["person_features"]

        print(f"\nInput Mode: {mode}")
        print("Feature Shape:", features.shape)
        print("Attention Shape:", output["attention_maps"][0].shape)
        print("Padding Check:", torch.all(features[~person_mask] == 0).item())
        print("Finite Check:", torch.isfinite(features).all().item())