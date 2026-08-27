"""Тесты VideoDataset: чтение аннотации, стратегии семплирования, форма тензоров."""

import csv
import importlib.util

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from video_dataset import VideoDataset, read_annotations
from video_wrapper import DecordVideo, OpenCVVideo

HAS_DECORD = importlib.util.find_spec("decord") is not None
requires_decord = pytest.mark.skipif(not HAS_DECORD, reason="decord is not installed")


# ----------------------------------------------------------------------
# Чтение аннотации
# ----------------------------------------------------------------------
def test_read_annotations_with_header(tmp_path):
    annotation = tmp_path / "ann.csv"
    annotation.write_text(
        "path_to_video,class_label\n/path/a.mp4,0\n/path/b.mp4,3\n", encoding="utf-8")
    assert read_annotations(annotation) == [("/path/a.mp4", 0), ("/path/b.mp4", 3)]


def test_read_annotations_without_header_and_tabs(tmp_path):
    annotation = tmp_path / "ann.tsv"
    annotation.write_text("/path/a.mp4\t0\n\n# комментарий\n/path/b.mp4\t7\n", encoding="utf-8")
    assert read_annotations(annotation) == [("/path/a.mp4", 0), ("/path/b.mp4", 7)]


def test_read_annotations_invalid_label(tmp_path):
    annotation = tmp_path / "ann.csv"
    annotation.write_text("path_to_video,class_label\n/path/a.mp4,cat\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_annotations(annotation)


def test_read_annotations_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_annotations(tmp_path / "nope.csv")


def test_dataset_len_and_properties(annotation_file):
    dataset = VideoDataset(annotation_file, "fixed", OpenCVVideo, num_frames=8)
    assert len(dataset) == 6
    assert dataset.labels == [0, 1, 2]
    assert dataset.num_classes == 3
    assert dataset.max_label == 2
    assert len(dataset.samples) == 6


def test_dataset_skip_missing(tmp_path, annotation_file, dataset_dir):
    rows = list(csv.reader(annotation_file.open(encoding="utf-8")))[1:]
    broken = tmp_path / "broken.csv"
    with broken.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path_to_video", "class_label"])
        writer.writerows(rows)
        writer.writerow(["/does/not/exist.mp4", 1])

    dataset = VideoDataset(
        broken, "fixed", OpenCVVideo, num_frames=8, skip_missing=True, data_root=dataset_dir)
    assert len(dataset) == 6

    with pytest.raises(FileNotFoundError):
        VideoDataset(
            broken, "fixed", OpenCVVideo, num_frames=8, skip_missing=False, data_root=dataset_dir)


def test_dataset_invalid_strategy(annotation_file):
    with pytest.raises(ValueError):
        VideoDataset(annotation_file, "uniform", OpenCVVideo, num_frames=8)


# ----------------------------------------------------------------------
# Стратегии семплирования кадров
# ----------------------------------------------------------------------
def test_fixed_sampling_uses_constant_step(annotation_file):
    dataset = VideoDataset(annotation_file, "fixed", OpenCVVideo, num_frames=16)
    indices = dataset._sample_frame_indices(64)

    assert indices.tolist() == [4 * i for i in range(16)]
    assert indices.min() >= 0 and indices.max() < 64


def test_fixed_sampling_clips_short_videos(annotation_file):
    dataset = VideoDataset(annotation_file, "fixed", OpenCVVideo, num_frames=16)
    indices = dataset._sample_frame_indices(5)

    assert len(indices) == 16
    assert indices.max() == 4  # кадры дублируются, выход за границу не допускается


def test_random_sampling_picks_one_frame_per_block(annotation_file):
    dataset = VideoDataset(annotation_file, "random", OpenCVVideo, num_frames=8)
    num_frames_available, num_frames = 32, 8
    block = num_frames_available / num_frames

    indices = dataset._sample_frame_indices(num_frames_available)

    assert len(indices) == num_frames
    for position, index in enumerate(indices):
        assert position * block <= index < (position + 1) * block

    # несколько вызовов дают разные наборы кадров (случайность работает)
    variants = {tuple(dataset._sample_frame_indices(num_frames_available)) for _ in range(10)}
    assert len(variants) > 1


# ----------------------------------------------------------------------
# __getitem__ / DataLoader
# ----------------------------------------------------------------------
@pytest.mark.parametrize("strategy", ["fixed", "random"])
def test_getitem_shapes_and_dtype(annotation_file, strategy):
    dataset = VideoDataset(annotation_file, strategy, OpenCVVideo, num_frames=8, image_size=64)
    video, label = dataset[0]

    assert video.shape == (8, 3, 64, 64)
    assert video.dtype == torch.float32
    assert label.dtype == torch.long
    # нормализация (x - 0.5) / 0.5 -> [-1, 1]
    assert video.min() >= -1.0 and video.max() <= 1.0


def test_random_strategy_produces_different_clips(annotation_file):
    dataset = VideoDataset(annotation_file, "random", OpenCVVideo, num_frames=8, image_size=64)
    first, _ = dataset[0]
    second, _ = dataset[0]
    assert not torch.equal(first, second)


def test_dataloader_batching(annotation_file):
    dataset = VideoDataset(annotation_file, "fixed", OpenCVVideo, num_frames=4, image_size=32)
    loader = DataLoader(dataset, batch_size=3, shuffle=True, num_workers=0)

    videos, labels = next(iter(loader))
    assert videos.shape == (3, 4, 3, 32, 32)
    assert labels.shape == (3,)
    assert labels.dtype == torch.long


@requires_decord
def test_dataset_works_with_both_loaders(annotation_file):
    opencv_video, opencv_label = VideoDataset(
        annotation_file, "fixed", OpenCVVideo, num_frames=4, image_size=32)[0]
    decord_video, decord_label = VideoDataset(
        annotation_file, "fixed", DecordVideo, num_frames=4, image_size=32)[0]

    assert opencv_video.shape == decord_video.shape
    assert opencv_label == decord_label
    assert torch.allclose(opencv_video, decord_video, atol=0.02)


def test_frames_are_not_constant(annotation_file):
    """Проверяем, что в клип действительно попадают разные кадры."""
    dataset = VideoDataset(annotation_file, "fixed", OpenCVVideo, num_frames=8, image_size=64)
    video, _ = dataset[0]
    frame_std = video.std(dim=(1, 2, 3))
    assert float(frame_std.std()) > 1e-4
    assert not np.allclose(video[0].numpy(), video[-1].numpy())
