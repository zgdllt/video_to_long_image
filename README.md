# video_to_long_image

从 GIF / 视频中等距采样若干帧，横向拼接成长图。

## 依赖

- Python 3.9+
- `opencv-python`
- `Pillow`
- `numpy`

## 安装

```bash
pip install opencv-python Pillow numpy
```

## 用法

```bash
python video_to_long_image.py -i input.mp4 -o out.png -n 12
```

### 常见参数

- `-n, --num-frames`: 采样帧数（默认 10）
- `--start-ratio`: 采样开始比例（默认 0.0）
- `--end-ratio`: 采样结束比例（默认 1.0）
- `--target-height`: 输出中每帧统一高度（默认 0，不缩放）
- `--frame-width`: 强制每帧宽度（默认 0）
- `--gap`: 帧间距（默认 0）
- `--background`: 背景色（`#RRGGBB` 或 `R,G,B`，默认白色）
- `--deduplicate-indices`: 去掉重复采样索引（可能少于 n）
- `--print-indices`: 打印采样索引

## 示例

1. 从视频中均匀抽 20 帧，统一高度 240，间距 8 像素：

```bash
python video_to_long_image.py -i demo.mp4 -o long.png -n 20 --target-height 240 --gap 8
```

1. 从 GIF 的中段采样（20% 到 80%）：

```bash
python video_to_long_image.py -i demo.gif -o long.jpg -n 15 --start-ratio 0.2 --end-ratio 0.8 --jpeg-quality 90
```
