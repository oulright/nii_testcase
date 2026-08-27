"""Тесты цикла обучения: train_one_epoch, оптимизатор, schedulers, запуск main.py."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

import main as train_script
from video_dataset import VideoDataset
from video_model import VisionTransformer
from video_wrapper import OpenCVVideo

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Небольшая конфигурация модели, чтобы тесты проходили на CPU.
TINY_MODEL = {"embed_dim": 96, "depth": 2, "num_heads": 4}


def make_tiny_model(num_classes: int = 3, num_frames: int = 4, image_size: int = 32) -> VisionTransformer:
    return VisionTransformer(
        img_size=image_size,
        patch_size=16,
        embed_dim=TINY_MODEL["embed_dim"],
        depth=TINY_MODEL["depth"],
        num_heads=TINY_MODEL["num_heads"],
        num_classes=num_classes,
        all_frames=num_frames,
    )


def make_args(**overrides) -> argparse.Namespace:
    """Namespace с аргументами по умолчанию (как у get_args) + переопределения."""
    defaults = {
        "path_to_annotation_file": None,
        "num_classes": 3,
        "device": "cpu",
        "batch_size": 2,
        "num_epochs": 1,
        "lr": 1e-3,
        "sampling_strategy": "fixed",
        "path_to_save": None,
        "num_frames": 4,
        "image_size": 32,
        "video_loader": "opencv",
        "data_root": None,
        "num_workers": 0,
        "val_split": 0.0,
        "embed_dim": TINY_MODEL["embed_dim"],
        "depth": TINY_MODEL["depth"],
        "num_heads": TINY_MODEL["num_heads"],
        "drop_path_rate": 0.0,
        "head_drop_rate": 0.0,
        "weight_decay": 1e-2,
        "label_smoothing": 0.0,
        "grad_clip_norm": None,
        "scheduler": "cosine",
        "min_lr": 1e-5,
        "gamma": 0.95,
        "warmup_fraction": 0.3,
        "amp": False,
        "log_dir": None,
        "log_interval": 0,
        "use_tensorboard": False,
        "checkpoint_path": None,
        "resume": False,
        "seed": 42,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


@pytest.fixture
def data_loader(annotation_file):
    dataset = VideoDataset(annotation_file, "fixed", OpenCVVideo, num_frames=4, image_size=32)
    return DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)


# ----------------------------------------------------------------------
# train_one_epoch
# ----------------------------------------------------------------------
def test_train_one_epoch_updates_parameters(data_loader):
    model = make_tiny_model()
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    device = torch.device("cpu")

    before = model.head.weight.detach().clone()
    metrics = train_script.train_one_epoch(
        model, criterion, data_loader, optimizer, None, device, epoch=0)

    after = model.head.weight.detach()
    assert not torch.equal(before, after), "Оптимизатор не обновил веса модели."
    assert set(metrics) >= {"loss", "accuracy", "lr", "num_samples", "num_batches", "epoch_time"}
    assert metrics["num_samples"] == len(data_loader.dataset)
    assert metrics["num_batches"] == len(data_loader)
    assert metrics["loss"] > 0
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_train_one_epoch_reduces_loss(data_loader):
    """За несколько эпох модель подстраивается под выборку (loss падает)."""
    model = make_tiny_model()
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    device = torch.device("cpu")

    losses = [
        train_script.train_one_epoch(
            model, criterion, data_loader, optimizer, None, device, epoch=epoch)["loss"]
        for epoch in range(4)
    ]
    assert losses[-1] < losses[0], f"Loss не уменьшается: {losses}"


def test_train_one_epoch_accepts_scheduler_and_clip(data_loader):
    model = make_tiny_model()
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)

    metrics = train_script.train_one_epoch(
        model,
        criterion,
        data_loader,
        optimizer,
        scheduler,
        torch.device("cpu"),
        epoch=0,
        grad_clip_norm=1.0,
        step_scheduler_per_batch=False,
    )
    assert metrics["loss"] == pytest.approx(metrics["loss"])  # не NaN
    assert torch.isfinite(torch.tensor(metrics["loss"]))


def test_accuracy_metric_is_a_fraction(data_loader):
    """Регрессия: метрика accuracy должна быть долей, а не числом верных ответов."""
    model = make_tiny_model()
    criterion = torch.nn.CrossEntropyLoss()

    expected_correct, total = 0, 0
    model.eval()
    with torch.no_grad():
        for videos, targets in data_loader:
            predictions = model(videos).argmax(dim=1)
            expected_correct += int((predictions == targets).sum())
            total += targets.numel()

    metrics = train_script.evaluate(model, criterion, data_loader, torch.device("cpu"))

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["accuracy"] == pytest.approx(expected_correct / total)


def test_evaluate(data_loader):
    model = make_tiny_model()
    criterion = torch.nn.CrossEntropyLoss()

    metrics = train_script.evaluate(
        model, criterion, data_loader, torch.device("cpu"), epoch=0)

    assert metrics["num_samples"] == len(data_loader.dataset)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["loss"] > 0


# ----------------------------------------------------------------------
# Оптимизатор и schedulers
# ----------------------------------------------------------------------
def test_optimizer_is_adamw_with_weight_decay_groups():
    model = make_tiny_model()
    optimizer = train_script.build_optimizer(model, make_args(weight_decay=0.05))

    assert isinstance(optimizer, torch.optim.AdamW)
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["weight_decay"] == 0.05
    assert optimizer.param_groups[1]["weight_decay"] == 0.0

    decay_ids = {id(param) for param in optimizer.param_groups[0]["params"]}
    no_decay_ids = {id(param) for param in optimizer.param_groups[1]["params"]}
    for name, param in model.named_parameters():
        if param.ndim <= 1 or name.endswith("bias") or name.endswith(".scale"):
            assert id(param) in no_decay_ids, name
        else:
            assert id(param) in decay_ids, name


@pytest.mark.parametrize(
    "name,expected_type,per_batch",
    [
        ("none", type(None), False),
        ("cosine", torch.optim.lr_scheduler.CosineAnnealingLR, False),
        ("exponential", torch.optim.lr_scheduler.ExponentialLR, False),
        ("onecycle", torch.optim.lr_scheduler.OneCycleLR, True),
    ],
)
def test_build_scheduler(name, expected_type, per_batch):
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    scheduler, step_per_batch = train_script.build_scheduler(
        name, optimizer, epochs=4, steps_per_epoch=3, lr=1e-3)

    assert isinstance(scheduler, expected_type)
    assert step_per_batch is per_batch


def test_build_scheduler_unknown_name():
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    with pytest.raises(ValueError):
        train_script.build_scheduler("plateau", optimizer, epochs=1, steps_per_epoch=1, lr=1e-3)


def test_onecycle_scheduler_changes_lr_per_batch(data_loader):
    model = make_tiny_model()
    optimizer = train_script.build_optimizer(model, make_args(lr=1e-3))
    scheduler, step_per_batch = train_script.build_scheduler(
        "onecycle", optimizer, epochs=2, steps_per_epoch=len(data_loader), lr=1e-3)

    initial_lr = optimizer.param_groups[0]["lr"]
    train_script.train_one_epoch(
        model,
        torch.nn.CrossEntropyLoss(),
        data_loader,
        optimizer,
        scheduler,
        torch.device("cpu"),
        epoch=0,
        step_scheduler_per_batch=step_per_batch,
    )
    assert optimizer.param_groups[0]["lr"] != initial_lr


def test_cosine_scheduler_decreases_lr():
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-2)
    scheduler, _ = train_script.build_scheduler(
        "cosine", optimizer, epochs=10, steps_per_epoch=1, lr=1e-2, min_lr=1e-5)

    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(5):
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])
    assert lrs == sorted(lrs, reverse=True), f"LR не убывает: {lrs}"


# ----------------------------------------------------------------------
# Построение модели и полный цикл обучения
# ----------------------------------------------------------------------
def test_build_model_uses_vit_base_by_default():
    model = train_script.build_model(
        make_args(embed_dim=768, depth=12, num_heads=12, num_frames=2, image_size=224),
        torch.device("cpu"))

    assert model.embed_dim == 768
    assert len(model.blocks) == 12
    assert model.head.out_features == 3


def test_build_model_rejects_odd_num_frames():
    with pytest.raises(ValueError):
        train_script.build_model(make_args(num_frames=7), torch.device("cpu"))


def test_train_loop_end_to_end(annotation_file, tmp_path):
    args = make_args(
        path_to_annotation_file=str(annotation_file),
        num_epochs=2,
        val_split=1 / 6,
        log_dir=str(tmp_path / "logs"),
        path_to_save=str(tmp_path / "model.pth"),
        checkpoint_path=str(tmp_path / "checkpoint.pth"),
        log_interval=1,
    )
    logger = train_script.setup_logging(args.log_dir)
    result = train_script.train(args, logger=logger)

    assert len(result["history"]) == 2
    assert (tmp_path / "model.pth").is_file()
    assert (tmp_path / "checkpoint.pth").is_file()
    assert (tmp_path / "checkpoint.best.pth").is_file()
    assert (tmp_path / "logs" / "train.log").is_file()

    with (tmp_path / "logs" / "metrics.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["val_acc"] != ""

    # state_dict можно загрузить обратно
    state_dict = torch.load(tmp_path / "model.pth", weights_only=True)
    assert "head.weight" in state_dict


def test_train_rejects_too_small_num_classes(annotation_file):
    args = make_args(path_to_annotation_file=str(annotation_file), num_classes=2)
    with pytest.raises(ValueError):
        train_script.train(args, logger=train_script.setup_logging(None))


def test_resume_from_checkpoint(annotation_file, tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pth"
    base_args = dict(
        path_to_annotation_file=str(annotation_file),
        num_epochs=1,
        checkpoint_path=str(checkpoint_path),
    )
    train_script.train(make_args(**base_args), logger=train_script.setup_logging(None))
    assert checkpoint_path.is_file()

    resumed_args = {**base_args, "num_epochs": 2, "resume": True}
    result = train_script.train(
        make_args(**resumed_args), logger=train_script.setup_logging(None))

    # обучение продолжилось со второй эпохи -> в истории только одна запись
    assert len(result["history"]) == 1
    assert result["history"][0]["epoch"] == 1


# ----------------------------------------------------------------------
# Запуск main.py как самостоятельного скрипта
# ----------------------------------------------------------------------
def test_main_script_cli(annotation_file, tmp_path):
    command = [
        sys.executable, str(PROJECT_ROOT / "main.py"),
        "--path_to_annotation_file", str(annotation_file),
        "--num_classes", "3",
        "--num_frames", "4",
        "--image_size", "32",
        "--batch_size", "2",
        "--num_epochs", "1",
        "--video_loader", "opencv",
        "--embed_dim", str(TINY_MODEL["embed_dim"]),
        "--depth", str(TINY_MODEL["depth"]),
        "--num_heads", str(TINY_MODEL["num_heads"]),
        "--scheduler", "cosine",
        "--log_dir", str(tmp_path / "logs"),
        "--path_to_save", str(tmp_path / "model.pth"),
        "--log_interval", "1",
    ]
    completed = subprocess.run(
        command, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=900)

    assert completed.returncode == 0, completed.stderr
    assert "TRAIN" in completed.stdout
    assert (tmp_path / "model.pth").is_file()
    assert (tmp_path / "logs" / "metrics.csv").is_file()


def test_main_script_help():
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=300)

    assert completed.returncode == 0
    for option in ("--path_to_annotation_file", "--num_classes", "--device", "--batch_size",
                   "--num_epochs", "--lr", "--sampling_strategy", "--path_to_save"):
        assert option in completed.stdout
