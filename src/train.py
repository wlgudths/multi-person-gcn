import torch
import argparse
from src.utils.seed import set_seed
from src.utils.config import load_config
from src.loader import build_loaders, build_model, build_loss, build_optimizer, build_scheduler, build_trainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)

    return parser.parse_args()

def train():
    args = parse_args()
    cfg = load_config(args.config)

    set_seed(cfg["experiment"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = build_loaders(cfg)[:2]

    model = build_model(cfg).to(device)
    criterion = build_loss(cfg).to(device)

    optimizer = build_optimizer(cfg, model, criterion)
    scheduler = build_scheduler(cfg, optimizer)

    trainer = build_trainer(
        config=cfg,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device)

    trainer.fit(train_loader, val_loader)


if __name__ == "__main__":
    train()