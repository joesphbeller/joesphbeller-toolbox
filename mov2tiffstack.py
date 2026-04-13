# I got a weird .m4v file from saving a video on powerpoint, and so Copilot helped me write this script to convert it to a volumetric TIFF stack. It extracts frames from the video, converts them to grayscale, and saves them as a multi-page TIFF file.

import cv2
import numpy as np
from tifffile import imwrite

def m4v_to_volumetric_tiff(input_file, output_file, frame_step=1):
    """
    Convert m4v video to volumetric TIFF.
    
    Args:
        input_file: Path to input .m4v file
        output_file: Path to output volumetric .tiff file
        frame_step: Extract every nth frame (1=all frames)
    """
    cap = cv2.VideoCapture(input_file)
    frames = []
    frame_count = 0
    
    print(f"Extracting frames from {input_file}...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_step == 0:
            # Convert BGR to grayscale for medical/volumetric data
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(gray)
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"  Processed {frame_count} frames...")
    
    cap.release()
    
    print(f"Stacking {len(frames)} frames into volumetric TIFF...")
    frames_array = np.array(frames, dtype=np.uint8)
    imwrite(output_file, frames_array)
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Convert video files to volumetric TIFF stacks. Supports most common movie formats (MP4, MOV, M4V, AVI, etc.). Validated to work with .mov and .m4v formats.",
        prog="mov2tiffstack.py"
    )
    parser.add_argument("input_file", help="Path to input video file")
    parser.add_argument("-o", "--output", default="volumetric_output.tiff", help="Path to output TIFF file (default: volumetric_output.tiff)")
    parser.add_argument("-s", "--step", type=int, default=1, help="Extract every nth frame (default: 1, extract all frames)")
    
    args = parser.parse_args()
    
    m4v_to_volumetric_tiff(args.input_file, args.output, args.step)