"""Тесты обёрток DecordVideo / OpenCVVideo."""

import importlib.util

import numpy as np
import pytest

from video_wrapper import (
    DecordVideo,
    IVideoWrapper,
    OpenCVVideo,
    available_video_loaders,
    get_video_loader,
)

HAS_DECORD = importlib.util.find_spec("decord") is not None
LOADERS = [OpenCVVideo, DecordVideo] if HAS_DECORD else [OpenCVVideo]
requires_decord = pytest.mark.skipif(not HAS_DECORD, reason="decord is not installed")


@pytest.mark.parametrize("loader_cls", LOADERS)
def test_is_video_wrapper(loader_cls):
    assert issubclass(loader_cls, IVideoWrapper)


@pytest.mark.parametrize("loader_cls", LOADERS)
def test_length_and_frame(loader_cls, single_video):
    video = loader_cls(single_video)
    assert video.get_length() == 32
    assert len(video) == 32

    frame = video.get_frame(0)
    assert isinstance(frame, np.ndarray)
    assert frame.dtype == np.uint8
    assert frame.ndim == 3 and frame.shape[-1] == 3

    last_frame = video.get_frame(31)
    assert last_frame.shape == frame.shape
    # кадры отличаются -> индексация действительно работает
    assert not np.array_equal(frame, last_frame)


@pytest.mark.parametrize("loader_cls", LOADERS)
def test_get_batch(loader_cls, single_video):
    video = loader_cls(single_video)
    indices = [0, 5, 10, 31]
    batch = video.get_batch(indices)

    assert batch.shape[0] == len(indices)
    assert batch.dtype == np.uint8
    for position, index in enumerate(indices):
        assert np.array_equal(batch[position], video.get_frame(index))


@pytest.mark.parametrize("loader_cls", LOADERS)
def test_get_batch_with_duplicates_and_unsorted(loader_cls, single_video):
    video = loader_cls(single_video)
    indices = [7, 7, 2, 7]
    batch = video.get_batch(indices)

    assert batch.shape[0] == 4
    assert np.array_equal(batch[0], batch[1])
    assert np.array_equal(batch[1], batch[3])
    assert not np.array_equal(batch[0], batch[2])


@requires_decord
def test_wrappers_agree_on_frames(single_video):
    """Обе обёртки возвращают кадры в RGB, поэтому результаты совпадают."""
    opencv_frames = OpenCVVideo(single_video).get_batch([0, 8, 16])
    decord_frames = DecordVideo(single_video).get_batch([0, 8, 16])

    assert opencv_frames.shape == decord_frames.shape
    assert np.allclose(
        opencv_frames.astype(np.int16), decord_frames.astype(np.int16), atol=2)


@pytest.mark.parametrize("loader_cls", LOADERS)
def test_out_of_range(loader_cls, single_video):
    video = loader_cls(single_video)
    with pytest.raises(IndexError):
        video.get_frame(32)
    with pytest.raises(IndexError):
        video.get_batch([0, 100])


@pytest.mark.parametrize("loader_cls", LOADERS)
def test_missing_file(loader_cls, tmp_path):
    with pytest.raises(FileNotFoundError):
        loader_cls(tmp_path / "does_not_exist.mp4")


def test_get_video_loader():
    assert get_video_loader("opencv") is OpenCVVideo
    assert get_video_loader("decord") is DecordVideo  # класс возвращается без импорта библиотеки
    assert get_video_loader("auto") in (OpenCVVideo, DecordVideo)
    assert "opencv" in available_video_loaders()
    with pytest.raises(ValueError):
        get_video_loader("ffmpeg")


def test_sequential_reading_is_consistent(single_video):
    """Последовательное чтение через get_frame совпадает с get_batch."""
    video = OpenCVVideo(single_video)
    sequential = np.stack([video.get_frame(i) for i in range(0, 10, 3)], axis=0)
    batch = video.get_batch([0, 3, 6, 9])
    assert np.array_equal(sequential, batch)
