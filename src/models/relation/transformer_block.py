import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, dim=128, heads=4, dropout=0.1):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, visualize=False):
        """
        Args:
            x:    [B, N, D]
            mask: [B, N]

        Returns:
            x:    [B, N, D]
            attention: [B, Heads, N, N]

        """

        mask = mask.bool()
        x = x.masked_fill(~mask.unsqueeze(-1), 0)

        safe_mask = mask.clone()
        safe_mask[~mask.any(dim=-1), 0] = True

        q = self.norm1(x)

        attended, attention = self.attention(
            q, q, q,
            key_padding_mask=~safe_mask,
            need_weights=visualize,
            average_attn_weights=False
        )

        x = x + self.dropout(attended)
        
        # Feed Forward Network
        x = x + self.dropout(self.ffn(self.norm2(x)))

        # Padding
        x = x.masked_fill(~mask.unsqueeze(-1), 0)

        if attention is not None:
            pair_mask = mask[:, None, :, None] & mask[:, None, None, :]
            attention = attention.masked_fill(~pair_mask, 0).detach()

        return x, attention


if __name__ == "__main__":
    model = TransformerBlock(dim=128, heads=4)
    model.eval()

    x = torch.randn(2, 3, 128)
    mask = torch.tensor([[True, True, False], [False, False, False]])

    with torch.no_grad():
        features, attention = model(x, mask, visualize=True)

    print("Feature Shape:", features.shape)
    print("Attention Shape:", attention.shape)
    print("Padding Check:", torch.all(features[~mask] == 0).item())
    print("Finite Check:", torch.isfinite(features).all().item())