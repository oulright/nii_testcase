"""
    Dataset для задачи Action Recognition.

    Читает CSV-аннотацию вида

        path_to_video,class_label
        /path/to/video_0.mp4,0
        /path/to/video_1.mp4,3

    и выдаёт пары (video, label), где video — тензор формы
    (num_frames, num_channels, height, width) dtype=float32,
    label — тензор dtype=int64.
"""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from video_wrapper import IVideoWrapper, OpenCVVideo

LOGGER = logging.getLogger(__name__)

__all__ = ["VideoDataset", "read_annotations"]

SamplingStrategy = Literal["fixed", "random"]
SAMPLING_STRATEGIES: tuple[str, ...] = ("fixed", "random")

# Значения нормализации из default_cfg модели (_cfg в video_model.py).
DEFAULT_MEAN: tuple[float, ...] = (0.5, 0.5, 0.5)
DEFAULT_STD: tuple[float, ...] = (0.5, 0.5, 0.5)


def _looks_like_int(value: str) -> bool:
    try:
        int(str(value).strip())
    except (TypeError, ValueError):
        return False
    return True


def _detect_delimiter(raw: str) -> str:
    """Определяет разделитель CSV по первой значимой строке файла."""
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for delimiter in ("\t", ";", ","):
            if delimiter in stripped:
                return delimiter
        break
    return ","


def read_annotations(path_to_annotation_file: str | Path) -> list[tuple[str, int]]:
    """
    Читает CSV-файл аннотаций и возвращает список пар (path_to_video, class_label).

    Поддерживаются:
      * файлы с заголовком и без него;
      * произвольные имена колонок — используются первая (путь) и вторая (метка);
      * разделители ',', ';' и '\\t' (определяются автоматически);
      * пустые строки и комментарии, начинающиеся с '#'.
    """
    path = Path(path_to_annotation_file)
    if not path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {path}")

    raw = path.read_text(encoding="utf-8-sig")
    delimiter = _detect_delimiter(raw)

    samples: list[tuple[str, int]] = []
    with io.StringIO(raw, newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream, delimiter=delimiter), start=1):
            row = [cell.strip() for cell in row if str(cell).strip() != ""]
            if not row or row[0].startswith("#"):
                continue
            if len(row) < 2:
                raise ValueError(
                    f"{path}:{line_number}: expected at least 2 columns "
                    f"(path_to_video, class_label), got {len(row)}."
                )
            path_to_video, class_label = row[0], row[1]
            if not _looks_like_int(class_label):
                if line_number == 1 and not samples:
                    continue  # строка заголовка
                raise ValueError(
                    f"{path}:{line_number}: class_label must be an integer, "
                    f"got '{class_label}'."
                )
            samples.append((path_to_video, int(class_label)))

    if not samples:
        raise ValueError(f"Annotation file '{path}' does not contain any samples.")
    return samples


class VideoDataset(Dataset):
    """
    Датасет видеофайлов для обучения модели Action Recognition.

    Parameters
    ----------
    path_to_annotation_file : str | Path
        Путь к CSV-файлу аннотаций (колонки: path_to_video, class_label).
    sampling_strategy : {'fixed', 'random'}
        'fixed'  — num_frames кадров с фиксированным шагом по всему видео;
        'random' — видео делится на num_frames равных блоков, из каждого блока
                   случайно выбирается один кадр.
    video_loader : type[IVideoWrapper]
        Класс-обёртка для чтения видео (DecordVideo или OpenCVVideo).
    num_frames : int
        Число кадров на входе модели (должно совпадать с all_frames модели).
    image_size : int
        Размер стороны кадра после resize (модель ожидает 224x224).
    data_root : str | Path | None
        Корень, относительно которого разрешаются относительные пути.
        По умолчанию — директория файла аннотаций.
    skip_missing : bool
        Пропускать ли записи о несуществующих файлах (иначе — ошибка).
    loader_kwargs : dict | None
        Дополнительные аргументы конструктора video_loader.
    """

    def __init__(self,
                 path_to_annotation_file: str | Path,
                 sampling_strategy: SamplingStrategy = "fixed",
                 video_loader: type[IVideoWrapper] = OpenCVVideo,
                 num_frames: int = 16,
                 image_size: int = 224,
                 mean: Sequence[float] = DEFAULT_MEAN,
                 std: Sequence[float] = DEFAULT_STD,
                 data_root: str | Path | None = None,
                 skip_missing: bool = True,
                 loader_kwargs: dict | None = None,
                 transform: Callable[[np.ndarray], np.ndarray] | None = None,
                 ):
        super().__init__()

        if sampling_strategy not in SAMPLING_STRATEGIES:
            raise ValueError(
                f"Unknown sampling_strategy '{sampling_strategy}'. "
                f"Expected one of {SAMPLING_STRATEGIES}."
            )
        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}.")
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}.")

        self.path_to_annotation_file = Path(path_to_annotation_file)
        self.sampling_strategy = sampling_strategy
        self.video_loader = video_loader
        self.num_frames = int(num_frames)
        self.image_size = int(image_size)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.transform = transform
        self.loader_kwargs = dict(loader_kwargs or {})

        root = Path(data_root) if data_root is not None else self.path_to_annotation_file.parent
        self.data_root = root

        self._samples: list[tuple[Path, int]] = []
        for path_to_video, label in read_annotations(self.path_to_annotation_file):
            video_path = self._resolve_path(path_to_video)
            if video_path is None:
                message = f"Video file not found: {path_to_video} (data_root='{root}')."
                if not skip_missing:
                    raise FileNotFoundError(message)
                LOGGER.warning("%s Skipping the sample.", message)
                continue
            self._samples.append((video_path, label))

        if not self._samples:
            raise ValueError(
                f"No valid samples found for annotation file '{self.path_to_annotation_file}'."
            )

        self.labels = sorted({label for _, label in self._samples})
        LOGGER.info(
            "VideoDataset: %d samples, num_frames=%d, image_size=%d, "
            "sampling_strategy='%s', loader=%s.",
            len(self._samples), self.num_frames, self.image_size,
            self.sampling_strategy, self.video_loader.__name__,
        )

    # ------------------------------------------------------------------
    # Свойства
    # ------------------------------------------------------------------
    @property
    def samples(self) -> list[tuple[Path, int]]:
        """Список пар (путь к видео, метка класса)."""
        return list(self._samples)

    @property
    def num_classes(self) -> int:
        """Число различных меток классов в аннотации."""
        return len(self.labels)

    @property
    def max_label(self) -> int:
        """Максимальная метка класса в аннотации."""
        return max(self.labels)

    # ------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------
    def _resolve_path(self, path_to_video: str) -> Path | None:
        candidate = Path(path_to_video)
        if candidate.is_file():
            return candidate
        candidate = self.data_root / path_to_video
        if candidate.is_file():
            return candidate
        return None

    def _sample_frame_indices(self, num_frames_available: int) -> np.ndarray:
        """
        Возвращает массив из self.num_frames индексов кадров.
        """
        if num_frames_available <= 0:
            raise ValueError("Video contains no frames.")

        if self.sampling_strategy == "fixed":
            # Равномерный шаг по всему видео: floor(i * L / T).
            # Если кадров меньше, чем нужно, последние кадры дублируются.
            indices = np.floor(
                np.arange(self.num_frames, dtype=np.float64)
                * num_frames_available / self.num_frames
            ).astype(np.int64)
        else:  # 'random'
            # Видео делится на num_frames равных блоков, из каждого блока
            # выбирается один случайный кадр.
            # torch RNG используется вместо numpy, т.к. PyTorch инициализирует
            # его отдельным seed'ом для каждого worker'а DataLoader.
            block = num_frames_available / self.num_frames
            offsets = torch.rand(self.num_frames, dtype=torch.float64) * block
            indices = torch.floor(
                torch.arange(self.num_frames, dtype=torch.float64) * block + offsets
            ).numpy().astype(np.int64)

        return np.clip(indices, 0, num_frames_available - 1)

    def _load_clip(self, path_to_video: Path) -> np.ndarray:
        """Читает num_frames кадров -> uint8 массив (T, H, W, 3) в RGB."""
        video = self.video_loader(path_to_video, **self.loader_kwargs)
        indices = self._sample_frame_indices(video.get_length())
        frames = video.get_batch(indices.tolist())
        if self.transform is not None:
            frames = self.transform(frames)
        return frames

    def _preprocess(self, frames: np.ndarray) -> torch.Tensor:
        """(T, H, W, 3) uint8 -> (T, 3, image_size, image_size) float32."""
        import cv2

        processed = []
        for frame in frames:
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            height, width = frame.shape[:2]
            if (height, width) != (self.image_size, self.image_size):
                interpolation = cv2.INTER_AREA if max(height, width) > self.image_size \
                    else cv2.INTER_LINEAR
                frame = cv2.resize(
                    frame, (self.image_size, self.image_size), interpolation=interpolation)
            processed.append(frame)

        video = torch.from_numpy(np.stack(processed, axis=0)).permute(0, 3, 1, 2)
        video = video.to(torch.float32).div_(255.0)
        return (video - self.mean) / self.std

    # ------------------------------------------------------------------
    # Интерфейс torch.utils.data.Dataset
    # ------------------------------------------------------------------
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path_to_video, label = self._samples[index]
        frames = self._load_clip(path_to_video)
        video = self._preprocess(frames)
        return video, torch.tensor(label, dtype=torch.long)

    def __len__(self) -> int:
        return len(self._samples)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(num_samples={len(self)}, num_frames={self.num_frames}, "
            f"image_size={self.image_size}, sampling_strategy='{self.sampling_strategy}', "
            f"video_loader={self.video_loader.__name__})"
        )
