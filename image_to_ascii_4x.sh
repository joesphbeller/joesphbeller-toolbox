#!/usr/bin/env bash

set -euo pipefail

usage() {
	cat <<'EOF'
Usage: image_to_ascii_4x.sh <image-path>

Upscales the image by 4x with ImageMagick, then feeds it to image-to-ascii.

Environment overrides:
  IMAGE_TO_ASCII_CMD  ASCII converter command (default: image-to-ascii)
  UPSCALE_FACTOR      Resize percentage passed to ImageMagick (default: 400%)
EOF
}

if [[ $# -ne 1 ]]; then
	usage >&2
	exit 1
fi

input_image="$1"

if [[ ! -f "$input_image" ]]; then
	echo "Error: input image not found: $input_image" >&2
	exit 1
fi

ascii_cmd="${IMAGE_TO_ASCII_CMD:-image-to-ascii}"
upscale_factor="${UPSCALE_FACTOR:-1000%}"

if ! command -v magick >/dev/null 2>&1; then
	echo "Error: ImageMagick 'magick' command not found on PATH." >&2
	exit 1
fi

if ! command -v "$ascii_cmd" >/dev/null 2>&1; then
	echo "Error: ASCII tool not found on PATH: $ascii_cmd" >&2
	exit 1
fi

tmp_image="$(mktemp "${TMPDIR:-/tmp}/image-to-ascii-4x.XXXXXX.png")"
cleanup() {
	rm -f "$tmp_image"
}
trap cleanup EXIT

magick "$input_image" -filter Lanczos -resize "$upscale_factor" "$tmp_image"
"$ascii_cmd" -i "$tmp_image"