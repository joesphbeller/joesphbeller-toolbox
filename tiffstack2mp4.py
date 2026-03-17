#!/usr/bin/env python3
"""Convert a TIFF stack to MP4.

Supports either:
1) A directory containing TIFF files (each file is one frame), or
2) A single multi-page TIFF file.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from PIL import Image, ImageOps, ImageSequence
except ImportError:
    print("Error: Pillow is required. Install it with: pip install pillow")
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert TIFF stack to MP4")
    parser.add_argument(
        "input_path",
        help="Directory of .tif/.tiff files, or a single multi-page TIFF file",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output MP4 path (default: derived from input name)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Frames per second in the output video (default: 10)",
    )
    parser.add_argument(
        "--resize",
        action="store_true",
        help="Resize all frames to match the first frame size if dimensions differ",
    )
    return parser.parse_args()


def tiff_files_in_directory(directory: Path) -> list[Path]:
    candidates = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    ]
    return sorted(candidates)


def derive_output_path(input_path: Path, output_arg: str | None) -> Path:
    if output_arg:
        return Path(output_arg)
    if input_path.is_dir():
        return input_path.with_suffix(".mp4")
    return input_path.with_suffix(".mp4")


def load_frames(input_path: Path) -> list[Image.Image]:
    frames: list[Image.Image] = []

    if input_path.is_dir():
        files = tiff_files_in_directory(input_path)
        if not files:
            raise ValueError(f"No TIFF files found in directory: {input_path}")
        for file_path in files:
            with Image.open(file_path) as img:
                frames.append(ImageOps.exif_transpose(img).convert("RGB"))
        return frames

    if input_path.is_file():
        with Image.open(input_path) as img:
            if img.n_frames <= 1:
                frames.append(ImageOps.exif_transpose(img).convert("RGB"))
            else:
                for page in ImageSequence.Iterator(img):
                    frames.append(ImageOps.exif_transpose(page).convert("RGB"))
        return frames

    raise ValueError(f"Input path does not exist: {input_path}")


def normalize_frame_sizes(frames: list[Image.Image], resize: bool) -> list[Image.Image]:
    if not frames:
        raise ValueError("No frames were loaded")

    target_size = frames[0].size
    mismatched = [idx for idx, frame in enumerate(frames) if frame.size != target_size]

    if not mismatched:
        return frames

    if not resize:
        sample_idx = mismatched[0]
        sample_size = frames[sample_idx].size
        raise ValueError(
            "Not all frames have the same size. "
            f"First frame is {target_size}, frame {sample_idx} is {sample_size}. "
            "Re-run with --resize."
        )

    return [frame.resize(target_size, Image.Resampling.BILINEAR) for frame in frames]


def encode_with_ffmpeg(frames: list[Image.Image], fps: float, output_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not installed or not on PATH")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tiff_stack_frames_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)

        for idx, frame in enumerate(frames):
            frame_path = temp_dir / f"frame_{idx:06d}.png"
            frame.save(frame_path, format="PNG")

        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(temp_dir / "frame_%06d.png"),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                "ffmpeg failed:\n"
                + (result.stderr.strip() or result.stdout.strip() or "unknown error")
            )


def main() -> None:
    args = parse_args()

    if args.fps <= 0:
        print("Error: --fps must be greater than 0")
        sys.exit(1)

    input_path = Path(args.input_path)
    output_path = derive_output_path(input_path, args.output)

    try:
        frames = load_frames(input_path)
        frames = normalize_frame_sizes(frames, resize=args.resize)
        encode_with_ffmpeg(frames, fps=args.fps, output_path=output_path)
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    print(f"Converted {len(frames)} frames to MP4: {output_path}")


if __name__ == "__main__":
    main()