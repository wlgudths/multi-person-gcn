import torch
from src.dataset.loader import build_loaders
from src.models.relation import RelationModel
from src.loss import ProtoGCNLoss, RelationLoss
from src.trainer import Trainer, RelationTrainer
from src.models.protogcn import ProtoGCNBaseline


MODEL_REGISTRY = {
    "protogcn": ProtoGCNBaseline,
    "relation": RelationModel
}

LOSS_REGISTRY = {
    "protogcn": ProtoGCNLoss,
    "relation": RelationLoss
}

OPTIMIZER_REGISTRY = {
    "sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW
}

TRAINER_REGISTRY = {
    "protogcn": Trainer,
    "relation": RelationTrainer
}


def get_registered(registry, config, section):
    name = config[section]["name"]

    if name not in registry:
        raise ValueError(f"Unsupported {section}: {name}")

    return registry[name]


def build_model(config):
    model_class = get_registered(MODEL_REGISTRY, config, "model")

    return model_class(config)


def build_loss(config):
    loss_class = get_registered(LOSS_REGISTRY, config, "loss")

    kwargs = {k: v for k, v in config["loss"].items() if k != "name"}

    return loss_class(**kwargs)


def build_optimizer(config, model, criterion):
    optimizer_class = get_registered(OPTIMIZER_REGISTRY, config, "optimizer")

    params = list(model.parameters()) + list(criterion.parameters())
    params = [p for p in params if p.requires_grad]

    kwargs = {k: v for k, v in config["optimizer"].items() if k != "name"}

    return optimizer_class(params, **kwargs)


def build_trainer(config, model, criterion, optimizer, device, scheduler=None):
    trainer_class = get_registered(TRAINER_REGISTRY, config, "trainer")

    return trainer_class(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        config=config,
        scheduler=scheduler)