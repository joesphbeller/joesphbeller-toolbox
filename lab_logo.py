# This is an interactive python script for the lab logo. 
# Previously written with help of Github Copilot and refactored on Sep 9, 2026

# %%
from PIL import Image, ImageOps, ImageChops, ImageFilter
import numpy as np

# Inputs (same images you provided in the last message)
logo_path = "/Users/josephbeller/Downloads/larina_lab/logo/logos/logo3.png"   # black logo of embryo and laser with transparent background
pattern_path = "/Users/josephbeller/Downloads/pancreas_pretty.png" # color pattern

# %%
# Load
logo = Image.open(logo_path).convert("RGBA")
# center-crop the pattern to the logo's aspect ratio, then resize to the logo size
pattern = Image.open(pattern_path).convert("RGB")
pattern = ImageOps.fit(pattern, logo.size, Image.BICUBIC)

show = 0
# Show both loaded images
if show == 1:
    logo.show()
    pattern.show()
#%%
# Separate channels
r,g,b,a = logo.split()

# Compute how the logo looks on a white background to correctly distinguish black vs white
white_bg = Image.new("RGBA", logo.size, (255,255,255,255))
visible_on_white = Image.alpha_composite(white_bg, logo).convert("L")  # 0 black .. 255 white

threshold = 200  # tweakable
mask_hard = visible_on_white.point(lambda x: 0 if x >= threshold else 255).convert("L")
# ensure nothing appears where the original was fully transparent
mask_hard = ImageChops.multiply(mask_hard, a)

result_hard = pattern.copy().convert("RGBA")
result_hard.putalpha(mask_hard)
result_hard

# %%
# Create a thin white border (this is mostly helpful if you want your layover to be visible with
# both light and dark modes).
# Make a thinner border (1 px)
radius = 1

# Reuse the previously created hard result
img = result_hard
r, g, b, a = img.split()

# Dilate the alpha with smaller radius
dilated = a.filter(ImageFilter.MaxFilter(size=2 * radius + 1))
stroke_alpha = ImageChops.subtract(dilated, a)

# Stroke layer
stroke_layer = Image.new("RGBA", img.size, (255, 255, 255, 0))
stroke_layer.putalpha(stroke_alpha)

# Composite with stroke behind
base = Image.new("RGBA", img.size, (0, 0, 0, 0))
with_stroke = Image.alpha_composite(base, stroke_layer)
final_img2 = Image.alpha_composite(with_stroke, img)

# Show the result
final_img2
# %%
