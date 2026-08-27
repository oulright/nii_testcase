"""Общие фикстуры тестов: синтетический датасет видео."""

import csv
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from make_synthetic_dataset import make_video  # noqa: E402  (после настройки sys.path)

NUM_CLASSES = 3
VIDEOS_PER_CLASS = 2
VIDEO_LENGTH = 32


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory) -> Path:
    """Создаёт небольшой синтетический датасет и CSV-аннотацию к нему."""
    root = tmp_path_factory.mktemp("synthetic_dataset")
    videos_dir = root / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for class_label in range(NUM_CLASSES):
        for sample_index in range(VIDEOS_PER_CLASS):
            path = make_video(
                videos_dir / f"class_{class_label}_sample_{sample_index}.mp4",
                class_label=class_label,
                num_frames=VIDEO_LENGTH)
            records.append((str(path.relative_to(root)), class_label))

    annotation_path = root / "train.csv"
    with annotation_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path_to_video", "class_label"])
        writer.writerows(records)

    return root


@pytest.fixture(scope="session")
def annotation_file(dataset_dir) -> Path:
    return dataset_dir / "train.csv"


@pytest.fixture(scope="session")
def single_video(dataset_dir) -> Path:
    return dataset_dir / "videos" / "class_0_sample_0.mp4"
