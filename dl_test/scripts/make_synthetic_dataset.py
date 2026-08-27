"""
    Генератор синтетического датасета для отладки и смоук-тестов.

    Создаёт короткие видеоролики (по классу — свой паттерн движения/цвета)
    и CSV-аннотацию вида:

        path_to_video,class_label
        videos/class_0_sample_0.mp4,0
        ...

    Пример:
        $ python3 scripts/make_synthetic_dataset.py --output_dir data/synthetic \
              --num_classes 3 --videos_per_class 4
"""

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np


def make_video(path: Path,
               class_label: int,
               num_frames: int = 32,
               height: int = 128,
               width: int = 128,
               fps: int = 8,
               rng: random.Random | None = None) -> Path:
    """Пишет видео, паттерн которого однозначно зависит от класса.

    Возвращает путь к созданному файлу (расширение может отличаться от
    запрошенного, если контейнер mp4 не поддерживается установленным OpenCV).
    """
    rng = rng or random.Random()
    path.parent.mkdir(parents=True, exist_ok=True)

    fourcc_name, suffix = "mp4v", ".mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc_name), fps, (width, height))
    if not writer.isOpened():  # fallback для окружений без поддержки mp4v
        fourcc_name, suffix = "MJPG", ".avi"
        path = path.with_suffix(suffix)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc_name), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to initialise (no usable codec).")

    base_color = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)][class_label % 5]
    box_size = max(8, width // 6)
    try:
        for frame_index in range(num_frames):
            frame = np.full((height, width, 3), 24, dtype=np.uint8)
            # Направление и скорость движения зависят от класса.
            speed = 1 + class_label
            period = max(1, width - box_size)
            offset = int((frame_index * speed) % (2 * period))
            x = offset if offset < period else 2 * period - offset
            y = int((height - box_size) * (0.5 + 0.4 * np.sin(frame_index / 4 + class_label)))
            cv2.rectangle(
                frame, (x, y), (x + box_size, y + box_size), base_color, thickness=-1)
            if rng.random() < 0.1:  # лёгкий шум, чтобы классы не были линейно разделимы по пикселям
                frame = np.clip(
                    frame.astype(np.int16) + rng.randint(-12, 12), 0, 255).astype(np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Generate a synthetic video dataset.")
    parser.add_argument("--output_dir", type=str, default="data/synthetic")
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--videos_per_class", type=int, default=4)
    parser.add_argument("--num_frames", type=int, default=32)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--annotation_name", type=str, default="train.csv")
    return parser.parse_args()


def main() -> Path:
    args = parse_args()
    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for class_label in range(args.num_classes):
        for sample_index in range(args.videos_per_class):
            path = make_video(
                videos_dir / f"class_{class_label}_sample_{sample_index}.mp4",
                class_label=class_label,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                fps=args.fps,
                rng=rng)
            records.append((str(path.relative_to(output_dir)), class_label))

    rng.shuffle(records)
    annotation_path = output_dir / args.annotation_name
    with annotation_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path_to_video", "class_label"])
        writer.writerows(records)

    print(f"Created {len(records)} videos in '{videos_dir}'.")
    print(f"Annotation file: {annotation_path}")
    return annotation_path


if __name__ == "__main__":
    main()
