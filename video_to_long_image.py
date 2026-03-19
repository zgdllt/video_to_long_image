#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
    ".wmv",
    ".flv",
    ".ts",
    ".mpeg",
    ".mpg",
}
GIF_EXTENSIONS = {".gif"}


@dataclass
class LoadedFrame:
    index: int
    image: Image.Image


def parse_rgb_color(value: str) -> Tuple[int, int, int]:
    value = value.strip().lower()
    if value.startswith("#"):
        hex_value = value[1:]
        if len(hex_value) == 3:
            hex_value = "".join(ch * 2 for ch in hex_value)
        if len(hex_value) != 6:
            raise argparse.ArgumentTypeError(
                f"无效颜色 {value!r}，HEX 颜色应为 #RRGGBB 或 #RGB"
            )
        try:
            return tuple(int(hex_value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"无效颜色 {value!r}") from exc

    parts = value.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"无效颜色 {value!r}，请使用 #RRGGBB 或 R,G,B"
        )
    try:
        rgb = tuple(int(p.strip()) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"无效颜色 {value!r}") from exc

    if any(ch < 0 or ch > 255 for ch in rgb):
        raise argparse.ArgumentTypeError("RGB 取值范围必须在 0~255")
    return rgb  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从 GIF/视频中等距采样若干帧并横向拼接成长图。"
    )
    parser.add_argument("-i", "--input", required=True, help="输入文件路径（GIF 或视频）")
    parser.add_argument("-o", "--output", required=True, help="输出图片路径（如 out.png）")
    parser.add_argument(
        "-n",
        "--num-frames",
        type=int,
        default=10,
        help="等距采样帧数，默认 10",
    )
    parser.add_argument(
        "--start-ratio",
        type=float,
        default=0.0,
        help="采样起始位置比例 [0,1)，默认 0.0",
    )
    parser.add_argument(
        "--end-ratio",
        type=float,
        default=1.0,
        help="采样结束位置比例 (0,1]，默认 1.0",
    )
    parser.add_argument(
        "--target-height",
        type=int,
        default=0,
        help="统一缩放到该高度（像素）。0 表示不缩放，默认 0",
    )
    parser.add_argument(
        "--frame-width",
        type=int,
        default=0,
        help="单帧强制宽度（像素）。0 表示按原比例，默认 0",
    )
    parser.add_argument(
        "--gap",
        type=int,
        default=0,
        help="帧与帧之间的空隙（像素），默认 0",
    )
    parser.add_argument(
        "--background",
        type=parse_rgb_color,
        default=(255, 255, 255),
        help="背景色，支持 #RRGGBB 或 R,G,B，默认白色",
    )
    parser.add_argument(
        "--deduplicate-indices",
        action="store_true",
        help="当源帧较少导致重复索引时去重（可能少于 num-frames）",
    )
    parser.add_argument(
        "--print-indices",
        action="store_true",
        help="打印最终采样的帧索引",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="当输出为 JPG/JPEG 时的质量，默认 95",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.num_frames <= 0:
        raise ValueError("--num-frames 必须大于 0")
    if args.target_height < 0:
        raise ValueError("--target-height 不能为负数")
    if args.frame_width < 0:
        raise ValueError("--frame-width 不能为负数")
    if args.gap < 0:
        raise ValueError("--gap 不能为负数")
    if not (0.0 <= args.start_ratio < 1.0):
        raise ValueError("--start-ratio 需满足 0 <= start < 1")
    if not (0.0 < args.end_ratio <= 1.0):
        raise ValueError("--end-ratio 需满足 0 < end <= 1")
    if args.start_ratio >= args.end_ratio:
        raise ValueError("--start-ratio 必须小于 --end-ratio")
    if not (1 <= args.jpeg_quality <= 100):
        raise ValueError("--jpeg-quality 需在 1~100 之间")


def is_gif(path: Path) -> bool:
    return path.suffix.lower() in GIF_EXTENSIONS


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def compute_sample_indices(
    total_frames: int,
    num_frames: int,
    start_ratio: float,
    end_ratio: float,
    deduplicate: bool,
) -> List[int]:
    if total_frames <= 0:
        raise ValueError("输入文件中没有可用帧")

    start_idx = int(math.floor(start_ratio * total_frames))
    end_idx_exclusive = int(math.ceil(end_ratio * total_frames))

    start_idx = min(max(start_idx, 0), total_frames - 1)
    end_idx_exclusive = min(max(end_idx_exclusive, start_idx + 1), total_frames)

    span = end_idx_exclusive - start_idx
    if span <= 0:
        raise ValueError("采样范围为空，请调整 --start-ratio 与 --end-ratio")

    if num_frames == 1:
        indices = [start_idx]
    else:
        # 在 [start_idx, end_idx_exclusive - 1] 中均匀采样（可重复）
        floats = np.linspace(start_idx, end_idx_exclusive - 1, num_frames)
        indices = [int(round(x)) for x in floats]

    indices = [min(max(i, start_idx), end_idx_exclusive - 1) for i in indices]

    if deduplicate:
        deduped: List[int] = []
        seen = set()
        for i in indices:
            if i not in seen:
                deduped.append(i)
                seen.add(i)
        indices = deduped

    if not indices:
        raise ValueError("去重后没有可用采样索引，请关闭 --deduplicate-indices 或减少采样数")

    return indices


def count_gif_frames(path: Path) -> int:
    with Image.open(path) as im:
        if not getattr(im, "is_animated", False):
            return 1
        return getattr(im, "n_frames", 1)


def count_video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"无法打开视频文件: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total > 0:
        return total

    # 某些编码不返回总帧数时，退化到顺序计数
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"无法打开视频文件: {path}")
    count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    return count


def load_frames_from_gif(path: Path, indices: Sequence[int]) -> List[LoadedFrame]:
    frames: List[LoadedFrame] = []
    with Image.open(path) as im:
        for idx in indices:
            im.seek(idx)
            frame = im.convert("RGB")
            frames.append(LoadedFrame(index=idx, image=frame.copy()))
    return frames


def load_frames_from_video(path: Path, indices: Sequence[int]) -> List[LoadedFrame]:
    target_set = set(indices)
    frames_dict: dict[int, LoadedFrame] = {}

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"无法打开视频文件: {path}")

    max_needed = max(indices)
    current = 0
    while current <= max_needed:
        ok, bgr = cap.read()
        if not ok:
            break
        if current in target_set:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            frames_dict[current] = LoadedFrame(index=current, image=pil_img)
            if len(frames_dict) == len(target_set):
                break
        current += 1

    cap.release()

    missing = [i for i in target_set if i not in frames_dict]
    if missing:
        raise ValueError(f"未能读取到这些视频帧: {missing[:10]}")

    return [frames_dict[i] for i in indices]


def resize_frames(
    frames: Sequence[LoadedFrame],
    target_height: int,
    frame_width: int,
) -> List[LoadedFrame]:
    resized: List[LoadedFrame] = []

    for item in frames:
        img = item.image
        w, h = img.size

        new_w, new_h = w, h

        if target_height > 0:
            ratio = target_height / h
            new_w = max(1, int(round(w * ratio)))
            new_h = target_height

        if frame_width > 0:
            new_w = frame_width
            if target_height > 0:
                new_h = target_height
            else:
                ratio = frame_width / w
                new_h = max(1, int(round(h * ratio)))

        if (new_w, new_h) != (w, h):
            img = ImageOps.contain(img, (new_w, new_h), method=Image.Resampling.LANCZOS)
            # contain 可能导致尺寸略小于目标，这里补齐到精确尺寸
            if img.size != (new_w, new_h):
                canvas = Image.new("RGB", (new_w, new_h), (0, 0, 0))
                x = (new_w - img.width) // 2
                y = (new_h - img.height) // 2
                canvas.paste(img, (x, y))
                img = canvas

        resized.append(LoadedFrame(index=item.index, image=img))

    return resized


def stitch_horizontal(
    frames: Sequence[LoadedFrame],
    gap: int,
    background: Tuple[int, int, int],
) -> Image.Image:
    if not frames:
        raise ValueError("没有可拼接的帧")

    widths = [f.image.width for f in frames]
    heights = [f.image.height for f in frames]

    total_width = sum(widths) + gap * (len(frames) - 1)
    total_height = max(heights)

    canvas = Image.new("RGB", (total_width, total_height), background)
    x = 0
    for item in frames:
        y = (total_height - item.image.height) // 2
        canvas.paste(item.image, (x, y))
        x += item.image.width + gap

    return canvas


def save_image(image: Image.Image, output_path: Path, jpeg_quality: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ext = output_path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        image.save(output_path, quality=jpeg_quality, optimize=True)
    else:
        image.save(output_path)


def detect_total_frames(input_path: Path) -> int:
    if is_gif(input_path):
        return count_gif_frames(input_path)
    if is_video(input_path):
        return count_video_frames(input_path)
    raise ValueError(
        f"不支持的输入格式: {input_path.suffix}。请使用 GIF 或常见视频格式（如 mp4/mov/avi）。"
    )


def load_sampled_frames(input_path: Path, indices: Sequence[int]) -> List[LoadedFrame]:
    if is_gif(input_path):
        return load_frames_from_gif(input_path, indices)
    if is_video(input_path):
        return load_frames_from_video(input_path, indices)
    raise ValueError("不支持的输入格式")


def run(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    total = detect_total_frames(input_path)
    indices = compute_sample_indices(
        total_frames=total,
        num_frames=args.num_frames,
        start_ratio=args.start_ratio,
        end_ratio=args.end_ratio,
        deduplicate=args.deduplicate_indices,
    )

    if args.print_indices:
        print(f"总帧数: {total}")
        print("采样索引:", indices)

    frames = load_sampled_frames(input_path, indices)
    frames = resize_frames(
        frames=frames,
        target_height=args.target_height,
        frame_width=args.frame_width,
    )

    merged = stitch_horizontal(
        frames=frames,
        gap=args.gap,
        background=args.background,
    )

    save_image(merged, output_path, jpeg_quality=args.jpeg_quality)

    print(f"完成：共采样 {len(frames)} 帧，已输出到 {output_path}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        validate_args(args)
        return run(args)
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
