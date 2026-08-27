"""
    Скрипт обучения VisionTransformer (video_model.py) для задачи Action Recognition.

    Пример запуска:
        $ python3 main.py --path_to_annotation_file /PATH/TO/ANNOTATION/FILE.csv

    Быстрый прогон на CPU (уменьшенная модель, синтетические данные):
        $ python3 scripts/make_synthetic_dataset.py --output_dir data/synthetic
        $ python3 main.py \
              --path_to_annotation_file data/synthetic/train.csv \
              --num_classes 3 \
              --num_epochs 2 \
              --batch_size 2 \
              --depth 2 --embed_dim 96 --num_heads 4 \
              --log_dir logs/run
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from video_dataset import VideoDataset
from video_model import VisionTransformer, vit_base_patch16_224
from video_wrapper import available_video_loaders, get_video_loader

LOGGER = logging.getLogger("video_training")

# Значения по умолчанию для ViT-B/16 (vit_base_patch16_224).
VIT_BASE_CONFIG = {"embed_dim": 768, "depth": 12, "num_heads": 12}


# ----------------------------------------------------------------------
# Аргументы командной строки
# ----------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(
        "Run Video Model training.",
        add_help=True)
    parser.add_argument(
        "--path_to_annotation_file",
        type=str,
        required=True,
        help="Path to the CSV file containing annotations."
        )
    parser.add_argument(
        "--num_classes",
        default=10,
        type=int,
        help="Number of action classes. Defaults to 10."
    )
    parser.add_argument(
        "--device",
        default="cpu",
        type=str,
        help="Device for training model. Defaults to \"cpu\"."
    )
    parser.add_argument(
        '--batch_size',
        default=8,
        type=int,
        help="Batch size. Defaults to 8."
    )
    parser.add_argument(
        "--num_epochs",
        default=10,
        type=int,
        help="Number of epochs. Defaults to 10."
    )
    parser.add_argument(
        "--lr",
        default=1e-3,
        type=float,
        help="Initial learning rate. Defaults to 1e-3."
    )
    parser.add_argument(
        "--sampling_strategy",
        default="fixed",
        type=str,
        help="Frame sampling strategy from one video clip. Defaults to \"fixed\"."
    )
    parser.add_argument(
        "--path_to_save",
        type=str,
        help="Path to save trained model state_dict in .pth format."
    )

    # --- данные / модель -------------------------------------------------
    parser.add_argument(
        "--num_frames",
        default=16,
        type=int,
        help="Number of frames per clip (model's `all_frames`). Defaults to 16."
    )
    parser.add_argument(
        "--image_size",
        default=224,
        type=int,
        help="Spatial size of input frames. Defaults to 224."
    )
    parser.add_argument(
        "--video_loader",
        default="auto",
        type=str,
        choices=["auto", "decord", "opencv"],
        help="Video decoding backend. 'auto' prefers decord if installed. Defaults to \"auto\"."
    )
    parser.add_argument(
        "--data_root",
        default=None,
        type=str,
        help="Root directory for relative video paths. Defaults to the annotation file directory."
    )
    parser.add_argument(
        "--num_workers",
        default=0,
        type=int,
        help="Number of DataLoader workers. Keep 0 when using decord with fork start method. Defaults to 0."
    )
    parser.add_argument(
        "--val_split",
        default=0.0,
        type=float,
        help="Fraction of the dataset used for validation (0 disables validation). Defaults to 0.0."
    )
    parser.add_argument(
        "--embed_dim",
        default=VIT_BASE_CONFIG["embed_dim"],
        type=int,
        help="Model width. Defaults to 768 (ViT-B). Reduce only for debugging."
    )
    parser.add_argument(
        "--depth",
        default=VIT_BASE_CONFIG["depth"],
        type=int,
        help="Number of transformer blocks. Defaults to 12 (ViT-B). Reduce only for debugging."
    )
    parser.add_argument(
        "--num_heads",
        default=VIT_BASE_CONFIG["num_heads"],
        type=int,
        help="Number of attention heads. Defaults to 12 (ViT-B). Reduce only for debugging."
    )
    parser.add_argument(
        "--drop_path_rate",
        default=0.0,
        type=float,
        help="Stochastic depth rate. Defaults to 0.0."
    )
    parser.add_argument(
        "--head_drop_rate",
        default=0.0,
        type=float,
        help="Dropout rate before the classification head. Defaults to 0.0."
    )

    # --- оптимизация -----------------------------------------------------
    parser.add_argument(
        "--weight_decay",
        default=1e-2,
        type=float,
        help="AdamW weight decay. Defaults to 1e-2."
    )
    parser.add_argument(
        "--label_smoothing",
        default=0.0,
        type=float,
        help="CrossEntropyLoss label smoothing. Defaults to 0.0."
    )
    parser.add_argument(
        "--grad_clip_norm",
        default=None,
        type=float,
        help="Max gradient norm (None disables clipping). Defaults to None."
    )
    parser.add_argument(
        "--scheduler",
        default="cosine",
        type=str,
        choices=["none", "cosine", "exponential", "onecycle"],
        help="Learning rate scheduler. Defaults to \"cosine\" (CosineAnnealingLR)."
    )
    parser.add_argument(
        "--min_lr",
        default=1e-5,
        type=float,
        help="Minimal LR for CosineAnnealingLR (eta_min). Defaults to 1e-5."
    )
    parser.add_argument(
        "--gamma",
        default=0.95,
        type=float,
        help="Decay factor for ExponentialLR. Defaults to 0.95."
    )
    parser.add_argument(
        "--warmup_fraction",
        default=0.3,
        type=float,
        help="Fraction of training used for the warmup phase of OneCycleLR (pct_start). Defaults to 0.3."
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use automatic mixed precision (CUDA only)."
    )

    # --- логирование / чекпоинты -----------------------------------------
    parser.add_argument(
        "--log_dir",
        default=None,
        type=str,
        help="Directory for train.log, metrics.csv and TensorBoard events. "
             "Console-only logging if omitted."
    )
    parser.add_argument(
        "--log_interval",
        default=10,
        type=int,
        help="Log training statistics every N batches. Defaults to 10."
    )
    parser.add_argument(
        "--use_tensorboard",
        action="store_true",
        help="Write TensorBoard events into --log_dir (requires tensorboard)."
    )
    parser.add_argument(
        "--checkpoint_path",
        default=None,
        type=str,
        help="Path to a checkpoint with model/optimizer/scheduler state (for --resume / periodic saving)."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from --checkpoint_path."
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed. Defaults to 42."
    )

    return parser.parse_known_args()


# ----------------------------------------------------------------------
# Вспомогательные функции
# ----------------------------------------------------------------------
class AverageMeter:
    """Скользящее среднее значение метрики."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, count: int = 1) -> None:
        self.total += float(value) * count
        self.count += count

    @property
    def avg(self) -> float:
        return self.total / self.count if self.count else 0.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(log_dir: str | Path | None = None, filename: str = "train.log") -> logging.Logger:
    """Настраивает логирование в консоль и (опционально) в файл."""
    logger = logging.getLogger("video_training")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):  # защита от повторной настройки
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="[%(asctime)s] %(levelname)-7s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(directory / filename, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def resolve_device(device: str, logger: logging.Logger) -> torch.device:
    try:
        resolved = torch.device(device)
    except RuntimeError as exc:
        raise ValueError(f"Invalid device '{device}': {exc}") from exc
    if resolved.type == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA is not available, falling back to CPU.")
        return torch.device("cpu")
    return resolved


def build_model(args, device: torch.device) -> nn.Module:
    """
    Создаёт модель. При значениях по умолчанию (768/12/12) используется
    фабричная функция vit_base_patch16_224, иначе — VisionTransformer
    с указанными параметрами (удобно для отладки на CPU).
    """
    if args.num_frames % 2 != 0:
        raise ValueError(
            f"num_frames must be divisible by tubelet_size=2, got {args.num_frames}.")

    model_kwargs = dict(
        num_classes=args.num_classes,
        img_size=args.image_size,
        all_frames=args.num_frames,
        drop_path_rate=args.drop_path_rate,
        head_drop_rate=args.head_drop_rate,
    )
    custom_config = (args.embed_dim, args.depth, args.num_heads)
    if custom_config == tuple(VIT_BASE_CONFIG.values()):
        model = vit_base_patch16_224(**model_kwargs)
    else:
        LOGGER.info(
            "Using a custom transformer config (embed_dim=%d, depth=%d, num_heads=%d).",
            args.embed_dim, args.depth, args.num_heads)
        model = VisionTransformer(
            patch_size=16,
            embed_dim=args.embed_dim,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            **model_kwargs)
    return model.to(device)


def build_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """
    Разделяет параметры на две группы: с weight decay и без него
    (bias, LayerNorm, позиционные эмбеддинги и параметры `scale` из CosAttention).
    """
    no_decay_names = set()
    if hasattr(model, "no_weight_decay"):
        no_decay_names = set(model.no_weight_decay())

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (name in no_decay_names
                or name.endswith("bias")
                or name.endswith(".scale")
                or param.ndim <= 1):
            no_decay.append(param)
        else:
            decay.append(param)
    LOGGER.info(
        "Parameter groups: %d tensors with weight decay, %d without.",
        len(decay), len(no_decay))
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_optimizer(model: nn.Module, args) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        build_param_groups(model, args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def build_scheduler(name: str,
                    optimizer: torch.optim.Optimizer,
                    *,
                    epochs: int,
                    steps_per_epoch: int,
                    lr: float,
                    min_lr: float = 1e-5,
                    gamma: float = 0.95,
                    warmup_fraction: float = 0.3):
    """
    Создаёт LR-scheduler.

    Возвращает пару (scheduler, step_per_batch):
      * CosineAnnealingLR / ExponentialLR обновляются раз в эпоху;
      * OneCycleLR — на каждом батче.
    """
    if name == "none":
        return None, False
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=min_lr), False
    if name == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma), False
    if name == "onecycle":
        if steps_per_epoch <= 0:
            raise ValueError("OneCycleLR requires a non-empty data loader.")
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            steps_per_epoch=steps_per_epoch,
            epochs=max(1, epochs),
            pct_start=min(max(warmup_fraction, 0.0), 1.0),
        ), True
    raise ValueError(
        f"Unknown scheduler '{name}'. Expected one of: none, cosine, exponential, onecycle.")


def build_data_loaders(args, logger: logging.Logger):
    """Создаёт train (и, при необходимости, val) DataLoader'ы."""
    video_loader = get_video_loader(args.video_loader)
    if args.video_loader == "auto":
        logger.info("Video loader '%s' selected automatically (available: %s).",
                    video_loader.__name__, ", ".join(available_video_loaders()))

    dataset_kwargs = dict(
        sampling_strategy=args.sampling_strategy,
        video_loader=video_loader,
        num_frames=args.num_frames,
        image_size=args.image_size,
        data_root=args.data_root,
    )
    dataset = VideoDataset(args.path_to_annotation_file, **dataset_kwargs)

    max_label = dataset.max_label
    if max_label >= args.num_classes:
        raise ValueError(
            f"Annotation contains class_label={max_label}, but num_classes={args.num_classes}. "
            f"Increase --num_classes (at least {max_label + 1}).")

    if args.video_loader == "decord" and args.num_workers > 0:
        logger.warning(
            "decord + num_workers>0 can be unstable with the 'fork' start method. "
            "Consider --num_workers 0 or --video_loader opencv if you hit crashes.")

    train_dataset: torch.utils.data.Dataset = dataset
    val_dataset: torch.utils.data.Dataset | None = None
    if args.val_split > 0:
        if not 0 < args.val_split < 1:
            raise ValueError(f"--val_split must be in (0, 1), got {args.val_split}.")
        num_val = int(round(len(dataset) * args.val_split))
        num_val = min(max(num_val, 1), len(dataset) - 1)
        train_dataset, val_dataset = random_split(
            dataset,
            [len(dataset) - num_val, num_val],
            generator=torch.Generator().manual_seed(args.seed))
        logger.info("Train/val split: %d/%d samples.", len(train_dataset), len(val_dataset))

    common = dict(
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda") if isinstance(args.device, str) else False,
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False, **common)
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False, **common)
    return train_loader, val_loader


# ----------------------------------------------------------------------
# Обучение / валидация
# ----------------------------------------------------------------------
def train_one_epoch(model: torch.nn.Module,
                    criterion: torch.nn.Module,
                    data_loader: torch.utils.data.DataLoader,
                    optimizer: torch.optim.Optimizer,
                    scheduler,
                    device: torch.device,
                    epoch: int = 0,
                    logger: logging.Logger | None = None,
                    log_interval: int = 10,
                    grad_clip_norm: float | None = None,
                    scaler: torch.amp.GradScaler | None = None,
                    step_scheduler_per_batch: bool = False,
                    ) -> dict:
    """
    Проводит одну эпоху обучения модели.

    Возвращает словарь со средними метриками эпохи:
    {'loss', 'accuracy', 'lr', 'num_samples', 'num_batches', 'epoch_time'}.
    """
    logger = logger or LOGGER
    model.train()

    loss_meter = AverageMeter()
    accuracy_meter = AverageMeter()
    num_batches = 0
    start_time = time.perf_counter()
    use_amp = scaler is not None

    for batch_index, (videos, targets) in enumerate(data_loader):
        videos = videos.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(videos)
            loss = criterion(outputs, targets)

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        if scheduler is not None and step_scheduler_per_batch:
            scheduler.step()

        with torch.no_grad():
            batch_size = targets.size(0)
            correct = (outputs.argmax(dim=1) == targets).sum().item()
            loss_meter.update(loss.item(), batch_size)
            accuracy_meter.update(correct / batch_size, batch_size)
            num_batches += 1

        if log_interval > 0 and (batch_index + 1) % log_interval == 0:
            logger.info(
                "Epoch %d | batch %d/%d | loss %.4f | acc %.4f | lr %.3e",
                epoch, batch_index + 1, len(data_loader),
                loss_meter.avg, accuracy_meter.avg,
                optimizer.param_groups[0]["lr"])

    epoch_time = time.perf_counter() - start_time
    metrics = {
        "loss": loss_meter.avg,
        "accuracy": accuracy_meter.avg,
        "lr": optimizer.param_groups[0]["lr"],
        "num_samples": loss_meter.count,
        "num_batches": num_batches,
        "epoch_time": epoch_time,
    }
    logger.info(
        "Epoch %d | TRAIN | loss %.4f | acc %.4f | lr %.3e | %.1f s",
        epoch, metrics["loss"], metrics["accuracy"], metrics["lr"], epoch_time)
    return metrics


@torch.no_grad()
def evaluate(model: torch.nn.Module,
             criterion: torch.nn.Module,
             data_loader: torch.utils.data.DataLoader,
             device: torch.device,
             epoch: int = 0,
             logger: logging.Logger | None = None) -> dict:
    """Вычисляет loss и accuracy на валидационной выборке."""
    logger = logger or LOGGER
    model.eval()

    loss_meter = AverageMeter()
    accuracy_meter = AverageMeter()

    for videos, targets in data_loader:
        videos = videos.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(videos)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        correct = (outputs.argmax(dim=1) == targets).sum().item()
        loss_meter.update(loss.item(), batch_size)
        accuracy_meter.update(correct / batch_size, batch_size)

    metrics = {
        "loss": loss_meter.avg,
        "accuracy": accuracy_meter.avg,
        "num_samples": loss_meter.count,
    }
    logger.info(
        "Epoch %d | VAL   | loss %.4f | acc %.4f",
        epoch, metrics["loss"], metrics["accuracy"])
    return metrics


# ----------------------------------------------------------------------
# Логирование метрик
# ----------------------------------------------------------------------
class MetricsLogger:
    """Пишет метрики в metrics.csv и (опционально) в TensorBoard."""

    FIELDS = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time")

    def __init__(self, log_dir: str | Path | None, use_tensorboard: bool = False):
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._csv_file = None
        self._csv_writer = None
        self.writer = None

        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.log_dir / "metrics.csv"
        write_header = not csv_path.exists()
        self._csv_file = csv_path.open("a", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self.FIELDS)
        if write_header:
            self._csv_writer.writeheader()
            self._csv_file.flush()

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=str(self.log_dir))
            except ImportError:
                LOGGER.warning("tensorboard is not installed, TensorBoard logging is disabled.")

    def log_epoch(self, epoch: int, train_metrics: dict, val_metrics: dict | None = None) -> None:
        if self._csv_writer is not None:
            row = {
                "epoch": epoch,
                "train_loss": round(train_metrics["loss"], 6),
                "train_acc": round(train_metrics["accuracy"], 6),
                "val_loss": round(val_metrics["loss"], 6) if val_metrics else "",
                "val_acc": round(val_metrics["accuracy"], 6) if val_metrics else "",
                "lr": train_metrics["lr"],
                "epoch_time": round(train_metrics["epoch_time"], 3),
            }
            self._csv_writer.writerow(row)
            self._csv_file.flush()

        if self.writer is not None:
            self.writer.add_scalar("train/loss", train_metrics["loss"], epoch)
            self.writer.add_scalar("train/accuracy", train_metrics["accuracy"], epoch)
            self.writer.add_scalar("train/lr", train_metrics["lr"], epoch)
            self.writer.add_scalar("train/epoch_time", train_metrics["epoch_time"], epoch)
            if val_metrics is not None:
                self.writer.add_scalar("val/loss", val_metrics["loss"], epoch)
                self.writer.add_scalar("val/accuracy", val_metrics["accuracy"], epoch)
            self.writer.flush()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        if self._csv_file is not None:
            self._csv_file.close()


def save_checkpoint(path: str | Path, model, optimizer, scheduler, epoch: int, metrics: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "metrics": metrics,
        },
        path)


# ----------------------------------------------------------------------
# Основной сценарий обучения
# ----------------------------------------------------------------------
def train(args, logger: logging.Logger | None = None) -> dict:
    logger = logger or setup_logging(args.log_dir)
    set_seed(args.seed)

    device = resolve_device(args.device, logger)
    logger.info("Training config: %s", vars(args))
    logger.info("Device: %s | torch %s | CUDA available: %s",
                device, torch.__version__, torch.cuda.is_available())

    train_loader, val_loader = build_data_loaders(args, logger)
    model = build_model(args, device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model: %s | trainable parameters: %.2fM",
                type(model).__name__, num_params / 1e6)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(model, args)
    scheduler, step_per_batch = build_scheduler(
        args.scheduler,
        optimizer,
        epochs=args.num_epochs,
        steps_per_epoch=len(train_loader),
        lr=args.lr,
        min_lr=args.min_lr,
        gamma=args.gamma,
        warmup_fraction=args.warmup_fraction,
    )
    logger.info("Optimizer: AdamW(lr=%.3e, weight_decay=%.3e) | scheduler: %s (%s)",
                args.lr, args.weight_decay, args.scheduler,
                "per batch" if step_per_batch else "per epoch")

    use_amp = bool(args.amp) and device.type == "cuda"
    if args.amp and not use_amp:
        logger.warning("--amp is enabled but the device is %s; running in fp32.", device.type)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp) if use_amp else None

    start_epoch = 0
    best_val_acc = float("-inf")
    if args.resume:
        if not args.checkpoint_path:
            raise ValueError("--resume requires --checkpoint_path.")
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_val_acc = float(checkpoint.get("metrics", {}).get("val_accuracy", float("-inf")))
        logger.info("Resumed from '%s' at epoch %d.", args.checkpoint_path, start_epoch)

    metrics_logger = MetricsLogger(args.log_dir, use_tensorboard=args.use_tensorboard)
    history: list[dict] = []
    last_record: dict | None = None

    try:
        for epoch in range(start_epoch, args.num_epochs):
            train_metrics = train_one_epoch(
                model=model,
                criterion=criterion,
                data_loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                epoch=epoch,
                logger=logger,
                log_interval=args.log_interval,
                grad_clip_norm=args.grad_clip_norm,
                scaler=scaler,
                step_scheduler_per_batch=step_per_batch,
            )

            val_metrics = None
            if val_loader is not None:
                val_metrics = evaluate(
                    model, criterion, val_loader, device, epoch=epoch, logger=logger)

            if scheduler is not None and not step_per_batch:
                scheduler.step()

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                "lr": train_metrics["lr"],
                "epoch_time": train_metrics["epoch_time"],
            }
            if val_metrics is not None:
                record["val_loss"] = val_metrics["loss"]
                record["val_accuracy"] = val_metrics["accuracy"]
            history.append(record)
            last_record = record
            metrics_logger.log_epoch(epoch, train_metrics, val_metrics)

            if args.checkpoint_path:
                save_checkpoint(
                    args.checkpoint_path, model, optimizer, scheduler, epoch, record)
                is_best = val_metrics is not None and val_metrics["accuracy"] > best_val_acc
                if is_best:
                    best_val_acc = val_metrics["accuracy"]
                    save_checkpoint(
                        Path(args.checkpoint_path).with_suffix(".best.pth"),
                        model, optimizer, scheduler, epoch, record)
                    logger.info("New best val accuracy: %.4f (epoch %d).", best_val_acc, epoch)
    except KeyboardInterrupt:  # pragma: no cover - интерактивный сценарий
        logger.warning("Training interrupted by user after epoch %d.", epoch)
        if args.checkpoint_path and last_record is not None:
            save_checkpoint(
                args.checkpoint_path, model, optimizer, scheduler, epoch, last_record)
    finally:
        metrics_logger.close()

    if args.path_to_save:
        path_to_save = Path(args.path_to_save)
        path_to_save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path_to_save)
        logger.info("Model state_dict saved to '%s'.", path_to_save)

    return {"history": history, "model": model}


if __name__ == "__main__":
    key_args, args = get_args()
    if args:
        print(f"[WARNING] Unused command line arguments: {args}", file=sys.stderr)
    train(key_args)
