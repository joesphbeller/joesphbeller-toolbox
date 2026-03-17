#!/usr/bin/env python3
# Thanks to this article for the idea: https://blog.simonfarshid.com/adapting-illustrations-to-dark-mode
# Thanks to Github Copilot for helping me quickly implement the code. Specificially, handling the file reading, output, and details regarding which image processing package to use.
"""
Image figure inversion script.

By default, this script flips neutral figure elements such as white backgrounds,
black text, and gray axes while leaving colorful plotted data unchanged.
That produces dark-mode friendly figures without breaking perceptual colormaps.
"""

import argparse
import os
import sys
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np


def invert_colors(image):
    """Invert all RGB channels while preserving alpha."""
    rgba_image = image.convert('RGBA')
    img_array = np.array(rgba_image)
    img_array[:, :, :3] = 255 - img_array[:, :, :3]
    return Image.fromarray(img_array, mode='RGBA')


def neutral_pixel_mask(rgb, threshold):
    """Return a mask for pixels that are close to grayscale."""
    channel_spread = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    return channel_spread <= threshold


def invert_neutral_pixels(image, threshold):
    """Invert figure chrome while keeping colorful plot content unchanged."""
    rgba_image = image.convert('RGBA')
    img_array = np.array(rgba_image)
    rgb = img_array[:, :, :3]
    alpha = img_array[:, :, 3] > 0
    mask = neutral_pixel_mask(rgb, threshold) & alpha
    rgb[mask] = 255 - rgb[mask]
    img_array[:, :, :3] = rgb
    return Image.fromarray(img_array, mode='RGBA')


def save_image(image, output_path):
    """Save the processed image with settings that avoid visible quality loss."""
    suffix = output_path.suffix.lower()
    image_to_save = image
    save_kwargs = {}

    if suffix in {'.jpg', '.jpeg'}:
        if image_to_save.mode == 'RGBA':
            flattened = Image.new('RGB', image_to_save.size, (0, 0, 0))
            flattened.paste(image_to_save, mask=image_to_save.getchannel('A'))
            image_to_save = flattened
        else:
            image_to_save = image_to_save.convert('RGB')
        save_kwargs.update({'quality': 95, 'subsampling': 0, 'optimize': True})
    elif suffix == '.png':
        save_kwargs.update({'compress_level': 1})

    image_to_save.save(output_path, **save_kwargs)


def process_image(input_path, mode='plot', neutral_threshold=18):
    """
    Process an image for dark-mode presentation.
    
    Args:
        input_path: Path to the input image file
        mode: 'plot' keeps colorful data intact, 'full' inverts all colors
        neutral_threshold: Maximum RGB channel spread to treat as grayscale
        
    Returns:
        Path to the output image file
    """
    # Load the image
    try:
        img = Image.open(input_path)
        img.load()
    except Exception as e:
        print(f"Error loading image: {e}")
        return None
    
    print(f"Processing image: {input_path}")
    print(f"Original size: {img.size}, mode: {img.mode}")
    
    if mode == 'plot':
        img_final = invert_neutral_pixels(img, neutral_threshold)
    else:
        img_final = invert_colors(img)
    
    # Generate output filename
    path = Path(input_path)
    output_filename = f"{path.stem}_inverted{path.suffix}"
    output_path = path.parent / output_filename
    
    # Save the processed image
    try:
        save_image(img_final, output_path)
        print(f"Saved processed image to: {output_path}")
        return output_path
    except Exception as e:
        print(f"Error saving image: {e}")
        return None


def main():
    """Main function to handle command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Invert figure backgrounds for dark mode without breaking colormaps.'
    )
    parser.add_argument('image_path', help='Path to the input image file')
    parser.add_argument(
        '--mode',
        choices=['plot', 'full'],
        default='plot',
        help='plot: invert only neutral figure elements; full: invert all colors',
    )
    parser.add_argument(
        '--neutral-threshold',
        type=int,
        default=18,
        help='Maximum RGB channel spread for a pixel to be treated as neutral',
    )
    args = parser.parse_args()

    input_path = args.image_path
    
    if not os.path.exists(input_path):
        print(f"Error: File '{input_path}' does not exist.")
        sys.exit(1)
    
    result = process_image(
        input_path,
        mode=args.mode,
        neutral_threshold=max(0, min(255, args.neutral_threshold)),
    )
    
    if result:
        print("Processing complete!")
    else:
        print("Processing failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
