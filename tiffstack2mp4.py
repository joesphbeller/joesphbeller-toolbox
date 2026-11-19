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
    import numpy as np
    from tqdm import tqdm
except ImportError as e:
    missing = "numpy" if "numpy" in str(e) else "tqdm" if "tqdm" in str(e) else "Pillow"
    print(f"Error: {missing} is required. Install it with: pip install {missing}")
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
    parser.add_argument(
        "--contrast-stretch",
        type=str,
        default=None,
        help="Contrast stretch percentiles as 'low,high' (e.g., '1,99'). "
             "Applied per-frame to float32 data for better visualization.",
    )
    return parser.parse_args()


def tiff_files_in_directory(directory: Path) -> list[Path]:
    candidates = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    ]
    return sorted(candidates)


def parse_contrast_stretch(arg: str | None) -> tuple[float, float] | None:
    """Parse contrast stretch argument like '1,99' into (1.0, 99.0)."""
    if arg is None:
        return None
    try:
        parts = arg.split(",")
        if len(parts) != 2:
            raise ValueError("Expected format: 'low,high' (e.g., '1,99')")
        low, high = float(parts[0]), float(parts[1])
        if not (0 <= low < high <= 100):
            raise ValueError("Percentiles must be between 0-100 with low < high")
        return (low, high)
    except ValueError as e:
        raise ValueError(f"Invalid contrast-stretch format: {e}")


def apply_contrast_stretch(
    frame: np.ndarray, percentiles: tuple[float, float]
) -> np.ndarray:
    """Apply contrast stretching based on percentiles."""
    low_pct, high_pct = percentiles
    low_val = np.percentile(frame, low_pct)
    high_val = np.percentile(frame, high_pct)
    
    if high_val <= low_val:
        # Flat image, return zeros
        return np.zeros_like(frame, dtype=np.float32)
    
    stretched = np.clip((frame - low_val) / (high_val - low_val), 0, 1)
    return stretched.astype(np.float32)


def normalize_float_frame(
    frame_array: np.ndarray, contrast_stretch: tuple[float, float] | None
) -> Image.Image:
    """Convert float32 frame to RGB image."""
    # Remove singleton dimensions
    frame_array = np.squeeze(frame_array)
    
    # Apply contrast stretching if requested
    if contrast_stretch:
        frame_array = apply_contrast_stretch(frame_array, contrast_stretch)
    else:
        # Simple min-max normalization
        frame_min = np.min(frame_array)
        frame_max = np.max(frame_array)
        if frame_max > frame_min:
            frame_array = (frame_array - frame_min) / (frame_max - frame_min)
        else:
            frame_array = np.zeros_like(frame_array, dtype=np.float32)
    
    # Convert to 8-bit
    frame_8bit = (frame_array * 255).astype(np.uint8)
    
    # Convert to RGB
    if frame_8bit.ndim == 2:
        # Grayscale
        return Image.fromarray(frame_8bit, mode="L").convert("RGB")
    elif frame_8bit.shape[2] == 3:
        # Already RGB
        return Image.fromarray(frame_8bit, mode="RGB")
    elif frame_8bit.shape[2] == 4:
        # RGBA, convert to RGB
        return Image.fromarray(frame_8bit[:, :, :3], mode="RGB")
    else:
        raise ValueError(f"Unsupported number of channels: {frame_8bit.shape[2]}")


def derive_output_path(input_path: Path, output_arg: str | None) -> Path:
    if output_arg:
        return Path(output_arg)
    if input_path.is_dir():
        return input_path.with_suffix(".mp4")
    return input_path.with_suffix(".mp4")


def load_frames(
    input_path: Path, contrast_stretch: tuple[float, float] | None = None
) -> list[Image.Image]:
    frames: list[Image.Image] = []

    if input_path.is_dir():
        files = tiff_files_in_directory(input_path)
        if not files:
            raise ValueError(f"No TIFF files found in directory: {input_path}")
        for file_path in tqdm(files, desc="Loading frames"):
            with Image.open(file_path) as img:
                img_array = np.array(img)
                if np.issubdtype(img_array.dtype, np.floating):
                    # Float data: use special handling
                    frames.append(normalize_float_frame(img_array, contrast_stretch))
                else:
                    # Regular image data
                    frames.append(ImageOps.exif_transpose(img).convert("RGB"))
        return frames

    if input_path.is_file():
        with Image.open(input_path) as img:
            if img.n_frames <= 1:
                img_array = np.array(img)
                if np.issubdtype(img_array.dtype, np.floating):
                    frames.append(normalize_float_frame(img_array, contrast_stretch))
                else:
                    frames.append(ImageOps.exif_transpose(img).convert("RGB"))
            else:
                for page in tqdm(ImageSequence.Iterator(img), total=img.n_frames, desc="Loading frames"):
                    img_array = np.array(page)
                    if np.issubdtype(img_array.dtype, np.floating):
                        frames.append(normalize_float_frame(img_array, contrast_stretch))
                    else:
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

        for idx, frame in enumerate(tqdm(frames, desc="Saving frames")):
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
            "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=in_range=full:out_range=full", # sep 19 2026: keep full color range so mp4 brightness matches the source tiffs
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-color_range", # sep 19 2026: keep full color range so mp4 brightness matches the source tiffs
            "2", # sep 19 2026: keep full color range so mp4 brightness matches the source tiffs
            str(output_path),
        ]

        print("Encoding video with ffmpeg...")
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

    # Parse contrast stretch argument
    try:
        contrast_stretch = parse_contrast_stretch(args.contrast_stretch)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    input_path = Path(args.input_path)
    output_path = derive_output_path(input_path, args.output)

    try:
        frames = load_frames(input_path, contrast_stretch=contrast_stretch)
        frames = normalize_frame_sizes(frames, resize=args.resize)
        encode_with_ffmpeg(frames, fps=args.fps, output_path=output_path)
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    print(f"Converted {len(frames)} frames to MP4: {output_path}")


if __name__ == "__main__":
    main()