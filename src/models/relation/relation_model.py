import torch
import torch.nn as nn

from .relation_head import RelationHead
from .appearance_encoder import AppearanceEncoder
from .person_transformer import PersonRelationTransformer


class RelationModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        transformer_cfg = cfg["person_transformer"]
        relation_cfg = cfg["relation_head"]

        self.input_mode = transformer_cfg["input_mode"]

        # AppearanceEncoder
        self.appearance_encoder = None

        if self.input_mode in ("appearance", "fusion"):
            self.appearance_encoder = AppearanceEncoder(cfg["appearance_encoder"]["ckpt_path"])

        self.person_transformer = PersonRelationTransformer(**transformer_cfg)

        # Relation Head
        if self.person_transformer.dim != relation_cfg["input_dim"]:
            raise ValueError("Transformer and Relation Head dimension mismatch")

        self.relation_head = RelationHead(relation_cfg)

    def forward(self, person_mask, bbox=None, crops=None, visualize=False):
        person_mask = person_mask.bool()
        appearance = None

        if self.appearance_encoder is not None:
            if crops is None:
                raise ValueError("Image crops are required")

            appearance = self.appearance_encoder(crops, person_mask)

        output = self.person_transformer(
            person_mask=person_mask,
            bbox=bbox,
            appearance=appearance,
            visualize=visualize)

        output["relation_logits"] = self.relation_head(output["person_features"], person_mask)

        if visualize:
            output["appearance_features"] = appearance

        return output


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from src.dataset.cad import SocialCADDataset, collate_social_cad
    from src.utils import load_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config("configs/social_cad.yaml")

    dataset = SocialCADDataset(cfg["dataset"])

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_social_cad)

    model = RelationModel(cfg["model"]).to(device)
    model.eval()

    batch = next(iter(loader))
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

    with torch.no_grad():
        output = model(
            person_mask=batch["person_mask"],
            bbox=batch["bbox"],
            crops=batch.get("crops"),
            visualize=True)

    logits = output["relation_logits"]
    relation_gt = batch["relation_gt"]
    relation_mask = batch["relation_mask"].bool()

    print("Total Samples:", len(dataset))
    print("BBox Shape:", batch["bbox"].shape)
    print("Feature Shape:", output["person_features"].shape)
    print("Relation Shape:", logits.shape)
    print("Relation GT Shape:", relation_gt.shape)
    print("Relation Mask Shape:", relation_mask.shape)

    print("Shape Check:", logits.shape == relation_gt.shape == relation_mask.shape)
    print("Symmetry Check:", torch.allclose(logits, logits.transpose(-1, -2), atol=1e-6))
    print("Finite Check:", torch.isfinite(logits).all().item())

    print("Valid Relations:", relation_mask.sum().item())
    print("Positive Relations:", (relation_gt[relation_mask] == 1).sum().item())
    print("Negative Relations:", (relation_gt[relation_mask] == 0).sum().item())

    data_cfg = {**cfg["dataset"], "load_crops": False}
    dataset = SocialCADDataset(data_cfg)

    positive = 0
    negative = 0
    frames_with_negative = 0

    for i in range(len(dataset)):
        sample = dataset[i]

        mask = torch.triu(sample["relation_mask"].bool(), diagonal=1)
        target = sample["relation_gt"][mask]

        pos = (target == 1).sum().item()
        neg = (target == 0).sum().item()

        positive += pos
        negative += neg
        frames_with_negative += int(neg > 0)

    print("Total Samples:", len(dataset))
    print("Positive Pairs:", positive)
    print("Negative Pairs:", negative)
    print("Frames with Negative:", frames_with_negative)