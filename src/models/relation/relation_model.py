import torch.nn as nn
from .relation_head import RelationHead
from .appearance_encoder import AppearanceEncoder
from .person_transformer import PersonRelationTransformer


class RelationModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        transformer_cfg = config["model"]["person_transformer"]
        relation_cfg = config["model"]["relation_head"]

        self.input_mode = transformer_cfg["input_mode"]

        # AppearanceEncoder
        self.appearance_encoder = None

        if self.input_mode in ("appearance", "fusion"):
            self.appearance_encoder = AppearanceEncoder(config["model"]["appearance_encoder"]["ckpt_path"])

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