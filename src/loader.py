import torch
from src.dataset.loader import build_loaders
from src.models.relation import RelationModel
from src.loss import ProtoGCNLoss, RelationLoss
from src.trainer import Trainer, RelationTrainer
from src.models.protogcn import ProtoGCNBaseline
from torch.optim.lr_scheduler import SequentialLR, ConstantLR, LinearLR, CosineAnnealingLR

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

SCHEDULER_REGISTRY = {
    "warmup_constant": ConstantLR,
    "warmup_linear": LinearLR,
    "warmup_cosine": CosineAnnealingLR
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

def build_scheduler(config, optimizer):
    scheduler_config = config.get("scheduler", {"name": "none"})
    name = scheduler_config["name"]

    if name == "none":
        return None

    scheduler_class = get_registered(SCHEDULER_REGISTRY, config, "scheduler")

    epochs = config["trainer"]["epochs"]
    warmup_epochs = scheduler_config["warmup_epochs"]
    start_factor = scheduler_config["start_factor"]
    min_lr = scheduler_config.get("min_lr", 0.0)

    base_lr = optimizer.param_groups[0]["lr"]
    decay_epochs = epochs - warmup_epochs

    if not (0 < warmup_epochs < epochs):
        raise ValueError("Invalid warmup_epochs")

    if not (0 <= min_lr <= base_lr):
        raise ValueError("Invalid min_lr")

    scheduler_args = {
        "warmup_constant": {
            "factor": 1.0,
            "total_iters": decay_epochs
        },

        "warmup_linear": {
            "start_factor": 1.0,
            "end_factor": min_lr / base_lr,
            "total_iters": decay_epochs
        },

        "warmup_cosine": {
            "T_max": decay_epochs,
            "eta_min": min_lr
        }
    }

    warmup = LinearLR(optimizer, start_factor=start_factor, end_factor=1.0, total_iters=warmup_epochs)
    decay = scheduler_class(optimizer, **scheduler_args[name])

    return SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[warmup_epochs])

def build_trainer(config, model, criterion, optimizer, device, scheduler=None):
    trainer_class = get_registered(TRAINER_REGISTRY, config, "trainer")

    return trainer_class(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        config=config,
        scheduler=scheduler)