import csv
import json
import torch
from tqdm import tqdm
from pathlib import Path
from loguru import logger
from tabulate import tabulate
from datetime import datetime
import torch.nn.functional as F
from src.utils.logger import setup_logger
from torch.utils.tensorboard import SummaryWriter


class Trainer:
    def __init__(self, model, criterion, optimizer, device, config, scheduler=None):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config

        exp_cfg = config["experiment"]
        trainer_cfg = config["trainer"]
        metric_cfg = trainer_cfg["metrics"]
        
        self.epochs = trainer_cfg["epochs"]
        self.val_interval = trainer_cfg["val_interval"]
        self.grad_clip = trainer_cfg["grad_clip"]
        self.use_amp = trainer_cfg["use_amp"] and device.type == "cuda"

        self.start_epoch = 1
        self.best_score = float("-inf")
        self.best_metric = trainer_cfg.get("best_metric", "acc")

        self.train_metric_keys = metric_cfg["train"]
        self.val_metric_keys = metric_cfg.get("val", self.train_metric_keys)

        run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(exp_cfg["save_dir"]) / exp_cfg["name"] / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        setup_logger(self.run_dir)

        self.writer = SummaryWriter(self.run_dir / "tensorboard")
        self.csv_path = self.run_dir / "train.csv"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        with open(self.run_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, default=str)

        self._init_csv()

        logger.info(f"Experiment: {self.run_dir}")
        logger.info(f"Device: {self.device}")

        if self.device.type == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

        logger.info(f"Experiment : {self.run_dir}")
        logger.info(f"Epochs     : {self.epochs}")
        logger.info(f"Val interval: {self.val_interval}")
        logger.info(f"AMP        : {self.use_amp}")

    def _init_csv(self):
        if self.csv_path.exists():
            return

        columns = ["epoch"]
        columns += [f"train_{key}" for key in self.train_metric_keys]
        columns += [f"val_{key}" for key in self.val_metric_keys]
        columns += ["lr"]

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(columns)
        
    def train_one_epoch(self, loader, epoch):
        self.model.train()
        self.criterion.train()

        total_loss = 0.0
        total_ce = 0.0
        total_csc = 0.0
        total_correct = 0
        total_samples = 0

        pbar = tqdm(loader, desc=f"Train {epoch}/{self.epochs}")

        for x, labels in pbar:
            x = x.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                logits, reconstructed_graph = self.model(x)
                losses = self.criterion(logits, reconstructed_graph, labels)
                loss = losses["loss"]

            self.scaler.scale(loss).backward()

            if self.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) + list(self.criterion.parameters()),
                    self.grad_clip
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_ce += losses["loss_ce"].item() * batch_size
            total_csc += losses["loss_csc"].item() * batch_size

            pred = logits.argmax(dim=1)
            total_correct += (pred == labels).sum().item()
            total_samples += batch_size

            pbar.set_postfix(
                loss=f"{total_loss / total_samples:.4f}",
                acc=f"{100.0 * total_correct / total_samples:.2f}%"
            )

        return {
            "loss": total_loss / total_samples,
            "loss_ce": total_ce / total_samples,
            "loss_csc": total_csc / total_samples,
            "acc": 100.0 * total_correct / total_samples
        }

    @torch.no_grad()
    def validate(self, loader, epoch):
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        pbar = tqdm(loader, desc=f"Val {epoch}/{self.epochs}")

        for x, labels in pbar:
            x = x.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                logits, _ = self.model(x)
                loss = F.cross_entropy(logits, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            pred = logits.argmax(dim=1)
            total_correct += (pred == labels).sum().item()
            total_samples += batch_size

            pbar.set_postfix(
                loss=f"{total_loss / total_samples:.4f}",
                acc=f"{100.0 * total_correct / total_samples:.2f}%"
            )

        return {
            "loss": total_loss / total_samples,
            "acc": 100.0 * total_correct / total_samples
        }

    def fit(self, train_loader, val_loader=None):
        for epoch in range(self.start_epoch, self.epochs + 1):
            train_metrics = self.train_one_epoch(train_loader, epoch)

            val_metrics = None
        
            if val_loader is not None:
                if epoch % self.val_interval == 0 or epoch == self.epochs:
                    val_metrics = self.validate(val_loader, epoch)

            lr = self.optimizer.param_groups[0]["lr"]

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    if val_metrics is not None:
                        self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            if val_metrics is not None:
                score = val_metrics[self.best_metric]

                if score > self.best_score:
                    self.best_score = score
                    self.save_checkpoint("best.pth", epoch)
                    logger.info(f"New best {self.best_metric}: {self.best_score:.2f}% at epoch {epoch}")

            self.save_checkpoint("last.pth", epoch)
            self._log(epoch, train_metrics, val_metrics, lr)
            self._print_epoch(epoch, train_metrics, val_metrics, lr)

        self.writer.close()

    def resume(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint["model"])
        self.criterion.load_state_dict(checkpoint["criterion"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])

        if self.scheduler is not None and "scheduler" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler"])

        self.start_epoch = checkpoint["epoch"] + 1
        saved_metric = checkpoint.get("best_metric", "acc")

        if saved_metric == self.best_metric:
            self.best_score = checkpoint.get("best_score", checkpoint.get("best_acc", float("-inf")))
        else:
            self.best_score = float("-inf")
            logger.warning("Best metric changed. Resetting best score.")

        logger.info(f"Resume epoch: {self.start_epoch}")
        logger.info(f"Best metric: {self.best_metric}")
        logger.info(f"Best score: {self.best_score}")

    def _log(self, epoch, train_metrics, val_metrics, lr):
        row = [epoch]

        for phase, keys, metrics in (
            ("train", self.train_metric_keys, train_metrics),
            ("val", self.val_metric_keys, val_metrics)
        ):
            for key in keys:
                value = metrics[key] if metrics is not None else None

                if value is not None:
                    self.writer.add_scalar(f"{phase}/{key}", value, epoch)

                row.append(value)

        self.writer.add_scalar("train/lr", lr, epoch)
        row.append(lr)

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    def save_checkpoint(self, filename, epoch):
        checkpoint = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "criterion": self.criterion.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_metric": self.best_metric,
            "best_score": self.best_score
        }

        if self.scheduler is not None:
            checkpoint["scheduler"] = self.scheduler.state_dict()

        path = self.run_dir / filename
        
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved: {path}")

    @staticmethod
    def _format_metric(key, value):
        if value is None:
            return "-"

        if key in ("acc", "precision", "recall", "f1"):
            return f"{value:.2f}%"

        if isinstance(value, int):
            return str(value)

        return f"{value:.4f}"
    
    def _print_epoch(self, epoch, train_metrics, val_metrics, lr):
        keys = list(dict.fromkeys(self.train_metric_keys + self.val_metric_keys))
        table = []

        for key in keys:
            train_value = train_metrics.get(key)
            val_value = val_metrics.get(key) if val_metrics is not None else None

            table.append([
                key,
                self._format_metric(key, train_value),
                self._format_metric(key, val_value)])

        table.append(["LR", f"{lr:.6f}", "-"])

        result = tabulate(table, headers=["Metric", "Train", "Validation"], tablefmt="grid")
        logger.info(f"\nEpoch {epoch}/{self.epochs}\n{result}")


class RelationTrainer(Trainer):
    def train_one_epoch(self, loader, epoch):
        return self._run_epoch(loader, epoch, training=True)

    @torch.no_grad()
    def validate(self, loader, epoch):
        return self._run_epoch(loader, epoch, training=False)

    def _run_epoch(self, loader, epoch, training):
        self.model.train(training)
        self.criterion.train(training)

        total_loss = 0.0
        total_pairs = 0

        positive_pairs = 0
        negative_pairs = 0

        positive_logit = 0.0
        negative_logit = 0.0

        positive_loss = 0.0
        negative_loss = 0.0

        tp = 0
        fp = 0
        tn = 0
        fn = 0

        phase = "Train" if training else "Val"
        pbar = tqdm(loader, desc=f"{phase} {epoch}/{self.epochs}")

        for batch in pbar:
            batch = {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}

            mask = torch.triu(batch["relation_mask"].bool(), diagonal=1)
            num_pairs = mask.sum().item()

            if num_pairs == 0:
                continue

            # Forward & Loss
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                output = self.model(
                    person_mask=batch["person_mask"],
                    bbox=batch["bbox"],
                    crops=batch.get("crops"))

                logits = output["relation_logits"]
                loss = self.criterion(logits, batch["relation_gt"], batch["relation_mask"])

            # Backward & Optimization
            if training:
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()

                if self.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

                self.scaler.step(self.optimizer)
                self.scaler.update()

            # Valid Relation Pairs
            scores = logits.detach().float()[mask]
            targets = batch["relation_gt"][mask].bool()

            positive = targets
            negative = ~targets

            # Binary Prediction
            pred = scores >= 0
            tp += (pred & positive).sum().item()
            fp += (pred & negative).sum().item()
            tn += (~pred & negative).sum().item()
            fn += (~pred & positive).sum().item()

            # Relation Statistics
            positive_pairs += positive.sum().item()
            negative_pairs += negative.sum().item()

            positive_logit += scores[positive].sum().item()
            negative_logit += scores[negative].sum().item()

            positive_loss += F.softplus(-scores[positive]).sum().item()
            negative_loss += F.softplus(scores[negative]).sum().item()

            total_loss += loss.item() * num_pairs
            total_pairs += num_pairs

            pbar.set_postfix(
                loss=f"{total_loss / total_pairs:.4f}",
                acc=f"{100.0 * (tp + tn) / total_pairs:.2f}%")

        if total_pairs == 0:
            raise RuntimeError(f"No valid relation pairs in {phase} loader")

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)

        return {
            "loss": total_loss / total_pairs,
            "acc": 100.0 * (tp + tn) / total_pairs,
            "precision": 100.0 * precision,
            "recall": 100.0 * recall,
            "f1": 100.0 * f1,
            "positive_logit": positive_logit / positive_pairs if positive_pairs else None,
            "negative_logit": negative_logit / negative_pairs if negative_pairs else None,
            "positive_loss": positive_loss / positive_pairs if positive_pairs else None,
            "negative_loss": negative_loss / negative_pairs if negative_pairs else None,
            "positive_pairs": positive_pairs,
            "negative_pairs": negative_pairs
        }