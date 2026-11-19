
import argparse
from pathlib import Path
from PIL import Image

parser = argparse.ArgumentParser(description="Batch crop JPEG images.")
parser.add_argument("directory", type=Path, help="Directory containing JPEGs")
parser.add_argument("--tl", type=int, nargs=2, required=True,
                    help="Top-left crop coordinate (x y)")
parser.add_argument("--br", type=int, nargs=2, required=True,
                    help="Bottom-right crop coordinate (x y)")

args = parser.parse_args()

input_dir = args.directory
output_dir = input_dir.parent / f"{input_dir.name}_cropped"

output_dir.mkdir(exist_ok=True)

crop_box = (*args.tl, *args.br)

files = sorted([
    *input_dir.glob("*.jpeg"),
    *input_dir.glob("*.jpg"),
    *input_dir.glob("*.png"),
])

if not files:
    raise SystemExit("No JPEG files found.")

for file in files:
    with Image.open(file) as img:
        cropped = img.crop(crop_box)
        cropped.save(output_dir / file.name, quality=95)

    print(f"Cropped: {file.name}")

print(f"\nFinished! {len(files)} images saved to:\n{output_dir}")
