"""
    Обёртки над библиотеками чтения видеофайлов.

    Обе реализации (`DecordVideo` и `OpenCVVideo`) возвращают кадры в виде
    numpy-массивов формы (height, width, 3) с типом uint8 в порядке каналов
    **RGB** (OpenCV по умолчанию читает BGR, поэтому кадры конвертируются,
    чтобы обе обёртки были взаимозаменяемы).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = ["IVideoWrapper", "DecordVideo", "OpenCVVideo"]


class IVideoWrapper(ABC):
    @abstractmethod
    def get_frame(self, index: int) -> np.ndarray:
        """
        Возвращает кадр из видео по индексу
        """
        raise NotImplementedError

    @abstractmethod
    def get_batch(self, indices: list[int]) -> np.ndarray:
        """
        Возвращает набор кадров по индексам
        """
        raise NotImplementedError

    @abstractmethod
    def get_length(self) -> int:
        """
        Возвращает длительность видео в кадрах
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Общие вспомогательные методы (не входят в обязательный интерфейс)
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.get_length()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(path_to_video={getattr(self, 'path_to_video', None)!r}, "
            f"num_frames={self.get_length() if getattr(self, '_ready', False) else 'n/a'})"
        )


class BaseVideoWrapper(IVideoWrapper):
    """
    Базовый класс с общей валидацией индексов и проверкой существования файла.
    """

    def __init__(self, path_to_video: str | Path):
        self.path_to_video = Path(path_to_video)
        if not self.path_to_video.is_file():
            raise FileNotFoundError(f"Video file not found: {self.path_to_video}")
        self._num_frames: int | None = None
        self._ready = False

    # ------------------------------------------------------------------
    def _validate_index(self, index: int) -> int:
        index = int(index)
        if index < 0:
            index += self.get_length()  # поддержка отрицательной индексации
        if not 0 <= index < self.get_length():
            raise IndexError(
                f"Frame index {index} is out of range for video "
                f"'{self.path_to_video}' with {self.get_length()} frames."
            )
        return index

    def _validate_indices(self, indices: Iterable[int]) -> np.ndarray:
        idx = np.asarray(list(indices), dtype=np.int64).reshape(-1)
        for i in idx:
            self._validate_index(int(i))
        return idx

    @staticmethod
    def _to_uint8_rgb(frame: np.ndarray) -> np.ndarray:
        """Приводит кадр к uint8 HxWx3 (RGB)."""
        if frame.ndim == 2:  # grayscale -> RGB
            frame = np.repeat(frame[:, :, None], 3, axis=-1)
        elif frame.shape[-1] == 4:  # RGBA -> RGB
            frame = frame[..., :3]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(frame)


class DecordVideo(BaseVideoWrapper):
    """
    Чтение видео с помощью библиотеки decord (https://github.com/dmlc/decord).

    Примечание: объекты `decord.VideoReader` небезопасны при использовании
    с multiprocessing + fork. Для DataLoader с num_workers > 0 рекомендуется
    стартовый метод 'spawn' либо обёртка OpenCVVideo.
    """

    def __init__(self,
                 path_to_video: str | Path,
                 ctx_id: int = 0,
                 num_threads: int = 1,
                 ):
        super().__init__(path_to_video)
        try:
            import decord
            from decord import VideoReader, cpu
        except ImportError as exc:  # pragma: no cover - зависит от окружения
            raise ImportError(
                "Библиотека decord не установлена. Установите её командой "
                "'pip install decord' или используйте OpenCVVideo."
            ) from exc

        # native bridge -> get_frame/get_batch возвращают numpy.ndarray
        decord.bridge.set_bridge("native")
        self._reader = VideoReader(
            str(self.path_to_video), ctx=cpu(ctx_id), num_threads=num_threads)
        self._num_frames = len(self._reader)
        if self._num_frames <= 0:
            raise ValueError(f"Video '{self.path_to_video}' contains no frames.")
        self._ready = True

    # ------------------------------------------------------------------
    def get_frame(self, index: int) -> np.ndarray:
        return self._to_uint8_rgb(self._reader[self._validate_index(index)].asnumpy())

    def get_batch(self, indices: list[int]) -> np.ndarray:
        idx = self._validate_indices(indices)
        if idx.size == 0:
            return np.empty((0, 0, 0, 3), dtype=np.uint8)
        # decord некорректно обрабатывает повторяющиеся индексы,
        # поэтому читаем только уникальные кадры и раскладываем их обратно.
        unique, inverse = np.unique(idx, return_inverse=True)
        frames = self._reader.get_batch(unique.tolist()).asnumpy()
        frames = np.stack([self._to_uint8_rgb(f) for f in frames], axis=0)
        return frames[inverse.reshape(-1)]

    def get_length(self) -> int:
        return int(self._num_frames)

    def get_fps(self) -> float:
        return float(self._reader.get_avg_fps())

    def close(self) -> None:
        del self._reader

    def __del__(self) -> None:  # pragma: no cover - зависит от сборщика мусора
        reader = getattr(self, "_reader", None)
        if reader is not None:
            del reader


class OpenCVVideo(BaseVideoWrapper):
    """
    Чтение видео с помощью библиотеки OpenCV (cv2.VideoCapture).

    Последовательные обращения к кадрам выполняются без seek'а, поэтому
    `get_batch` сортирует индексы и читает видео одним проходом.
    """

    def __init__(self,
                 path_to_video: str | Path,
                 api_preference: int | None = None,
                 ):
        super().__init__(path_to_video)
        import cv2

        self._cv2 = cv2
        capture = cv2.VideoCapture(str(self.path_to_video)) \
            if api_preference is None \
            else cv2.VideoCapture(str(self.path_to_video), api_preference)
        if not capture.isOpened():
            raise ValueError(f"OpenCV failed to open video '{self.path_to_video}'.")

        self._capture = capture
        num_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if num_frames <= 0:
            # В некоторых контейнерах метаданные отсутствуют — считаем кадры.
            num_frames = self._count_frames()
        if num_frames <= 0:
            capture.release()
            raise ValueError(f"Video '{self.path_to_video}' contains no frames.")

        self._num_frames = num_frames
        self._pos = -1          # индекс последнего прочитанного кадра
        self._last_frame: np.ndarray | None = None
        self._ready = True

    # ------------------------------------------------------------------
    def _count_frames(self) -> int:
        count = 0
        while True:
            ok, _ = self._capture.read()
            if not ok:
                break
            count += 1
        self._capture.release()
        self._capture = self._cv2.VideoCapture(str(self.path_to_video))
        self._pos = -1
        self._last_frame = None
        return count

    def _read_at(self, index: int) -> np.ndarray:
        """Читает кадр, переиспользуя позицию курсора при последовательном доступе."""
        index = self._validate_index(index)
        if self._pos == index and self._last_frame is not None:
            return self._last_frame

        if index != self._pos + 1:
            self._capture.set(self._cv2.CAP_PROP_POS_FRAMES, index)
            self._pos = -1

        ok, frame = self._capture.read()
        if not ok:
            raise IOError(
                f"Failed to decode frame {index} of video '{self.path_to_video}'."
            )
        self._pos = index
        self._last_frame = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        return self._last_frame

    # ------------------------------------------------------------------
    def get_frame(self, index: int) -> np.ndarray:
        return self._to_uint8_rgb(self._read_at(index))

    def get_batch(self, indices: list[int]) -> np.ndarray:
        idx = self._validate_indices(indices)
        if idx.size == 0:
            return np.empty((0, 0, 0, 3), dtype=np.uint8)

        order = np.argsort(idx, kind="stable")  # один проход по файлу
        frames: list[np.ndarray] = [None] * idx.size  # type: ignore[list-item]
        for source in order:
            source = int(source)
            frames[source] = self._read_at(int(idx[source]))
        return np.stack(frames, axis=0)

    def get_length(self) -> int:
        return int(self._num_frames)

    def get_fps(self) -> float:
        return float(self._capture.get(self._cv2.CAP_PROP_FPS) or 0.0)

    @property
    def resolution(self) -> tuple[int, int]:
        return (
            int(self._capture.get(self._cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._capture.get(self._cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "OpenCVVideo":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - зависит от сборщика мусора
        capture = getattr(self, "_capture", None)
        if capture is not None:
            capture.release()


def get_video_loader(name: str):
    """
    Возвращает класс-обёртку по имени: 'decord' | 'opencv' | 'auto'.
    'auto' выбирает decord, если он доступен, иначе OpenCV.
    """
    name = str(name).lower()
    if name == "opencv":
        return OpenCVVideo
    if name == "decord":
        return DecordVideo
    if name == "auto":
        try:  # pragma: no cover - зависит от окружения
            import decord  # noqa: F401

            return DecordVideo
        except ImportError:
            return OpenCVVideo
    raise ValueError(f"Unknown video loader '{name}'. Expected 'decord', 'opencv' or 'auto'.")


def available_video_loaders() -> Sequence[str]:
    """Список доступных в текущем окружении загрузчиков видео."""
    loaders = ["opencv"]
    try:  # pragma: no cover - зависит от окружения
        import decord  # noqa: F401

        loaders.insert(0, "decord")
    except ImportError:
        pass
    return tuple(loaders)
