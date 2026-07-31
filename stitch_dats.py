'''
Given a folder with a text file containing a list of directories with .dat files, this script will read the list of directories, find all .dat files in those directories, and stitch them together into a single output file in order.
ie inside STITCHED dir there is a .txt file named stitch_order.txt, in there is
dir1
dir2

Inside dir1 is
frame0000001.2048.SDOCT
...
to a non-fixed number of dats

Code will stitch and rename .dat files according to their ordering and put them inside the same directory that the .txt file is in

Additional order argument,
these dats are imaging over a volume and then being shifted. It's not gaurenteed that the shift is in the same direction of the scanning. In this case, I need an argument for this. The direction mismatch would be consistent for the entire dataset if it happened.
'''

import argparse
import datetime
import os
import re
import shutil
import sys


STITCH_ORDER_FILENAME = 'stitch_order.txt'

# Pure-stdlib natural sort: 'frame2' sorts before 'frame10'
_DIGIT_RUNS = re.compile(r'(\d+)')


class Tee:
    """Write to multiple streams simultaneously (e.g., stdout + log file). For logging"""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def natural_key(name):
    """Return a sort key so embedded numbers compare numerically.

    e.g. frame2 -> ('frame', 2), frame10 -> ('frame', 10)
    """
    return [int(part) if part.isdigit() else part
            for part in _DIGIT_RUNS.split(name)]


def parse_frame_pattern(filename):
    """Extract (prefix, counter_width, suffix) from a numbered frame filename.

    e.g. 'frame0000001.2048.SDOCT' -> ('frame', 7, '.2048.SDOCT')
    The longest run of digits in the filename is treated as the frame counter,
    and the output filenames are generated with that prefix/counter/suffix.
    """
    digit_runs = re.findall(r'\d+', filename)
    if not digit_runs:
        raise ValueError(
            f"Could not parse a frame number from filename '{filename}'. "
            "Expected a name like 'frame0000001.2048.SDOCT' containing a numeric counter."
        )
    counter = max(digit_runs, key=len)
    idx = filename.find(counter)
    prefix = filename[:idx]
    suffix = filename[idx + len(counter):]
    return prefix, len(counter), suffix


def find_frames(source_dir, extension=None):
    """Return naturally sorted frame filenames found in source_dir.

    If extension is None, look for '.dat' files first; if the directory has none,
    fall back to '.SDOCT' (the naming style shown in the spec's example:
    frame0000001.2048.SDOCT). Returns (files, extension_used).
    """
    if extension is not None:
        files = [f for f in os.listdir(source_dir) if f.endswith(extension)]
        return sorted(files, key=natural_key), extension

    for ext in ('.dat', '.SDOCT'):
        files = [f for f in os.listdir(source_dir) if f.endswith(ext)]
        if files:
            return sorted(files, key=natural_key), ext
    return [], None


def main():
    parser = argparse.ArgumentParser(
        description='Stitch (copy + sequentially rename) .dat frame files from the directories '
                    'listed in stitch_order.txt into the same directory as the txt file. '
                    'Original files are never modified or moved; existing files are never overwritten. '
                    'A timestamped log file is written to the output directory.'
    )
    parser.add_argument('path', type=str,
                        help='Path to the directory containing stitch_order.txt')
    parser.add_argument('--reverse', action='store_true',
                        help='Process the directories listed in stitch_order.txt in reverse order. '
                             'Use this when the volume shift direction is opposite to the scan direction. '
                             'Frames within each directory are always kept in natural order.')
    parser.add_argument('--extension', type=str, default=None,
                        help='File extension to match (e.g. ".dat"). Defaults to ".dat", '
                             'falling back to ".SDOCT" when no .dat files are present.')
    args = parser.parse_args()

    output_dir = os.path.abspath(args.path)
    if not os.path.isdir(output_dir):
        sys.exit(f"ERROR: directory does not exist: {output_dir}")

    # --- Set up logging: tee stdout and stderr to a timestamped log file ---
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(output_dir, f'stitch_log_{timestamp}.txt')
    log_file = open(log_path, 'w')

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    try:
        # --- Log run metadata (so the run can be replicated) ---
        print('=' * 60)
        print('Stitch log')
        print('=' * 60)
        print(f"Timestamp:           {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Working directory:   {os.getcwd()}")
        print(f"Command:             python {' '.join(sys.argv)}")
        print(f"Output directory:    {output_dir}")
        print(f"Log file:            {log_path}")
        print(f"Reverse (--reverse): {args.reverse}")
        if args.extension:
            print(f"Extension override:  {args.extension}")
        print('=' * 60)
        print()

        order_file = os.path.join(output_dir, STITCH_ORDER_FILENAME)
        if not os.path.isfile(order_file):
            sys.exit(f"ERROR: {STITCH_ORDER_FILENAME} not found in {output_dir}")

        with open(order_file, 'r') as f:
            raw_entries = [line.strip() for line in f.read().splitlines()]

        # Skip blank lines and comment lines (lines starting with '#')
        source_entries = [e for e in raw_entries if e and not e.startswith('#')]

        if not source_entries:
            sys.exit(f"ERROR: {STITCH_ORDER_FILENAME} contains no directory entries.")

        print(f"Directories listed in {STITCH_ORDER_FILENAME} (in listed order):")
        for i, e in enumerate(source_entries, 1):
            print(f"  {i}. {e}")
        print()

        if args.reverse:
            source_entries.reverse()
            print("NOTE: --reverse is set; directories will be processed in REVERSE order.")
            print("      Frames within each directory remain in natural (ascending) order.")
            print()

        # Resolve each entry (relative entries are relative to the txt file's directory)
        source_dirs = []
        for entry in source_entries:
            path = entry if os.path.isabs(entry) else os.path.join(output_dir, entry)
            if not os.path.isdir(path):
                sys.exit(f"ERROR: listed directory does not exist: {path}")
            source_dirs.append(path)

        # Collect frames per directory (only listdir once per directory)
        dir_frames = []
        extension_used = args.extension
        for src_dir in source_dirs:
            frames, ext_used = find_frames(src_dir, extension=args.extension)
            if not frames:
                sys.exit(f"ERROR: no files found in {src_dir} (looked for .dat, then .SDOCT)")
            if extension_used is None:
                extension_used = ext_used
            dir_frames.append((src_dir, frames))

        # Derive the output naming pattern from the very first frame file (in stitched order)
        first_dir, first_frames = dir_frames[0]
        prefix, counter_width, suffix = parse_frame_pattern(first_frames[0])
        example_counter = '1' + '0' * (counter_width - 1)
        print(f"Output naming pattern: {prefix}{example_counter}{suffix}")
        if extension_used is not None:
            print(f"Matching extension:   {extension_used}")
        print()

        # Copy + rename all frames sequentially across directories
        total = 0
        for src_dir, frames in dir_frames:
            print(f"{src_dir}: {len(frames)} frame(s)")
            for frame in frames:
                total += 1
                new_name = f"{prefix}{total:0{counter_width}d}{suffix}"
                dst = os.path.join(output_dir, new_name)
                if os.path.exists(dst):
                    sys.exit(
                        f"ERROR: refusing to overwrite existing file: {dst}\n"
                        "Remove the existing stitched files (or use a fresh output directory) and re-run."
                    )
                src = os.path.join(src_dir, frame)
                shutil.copy2(src, dst)
                print(f"  {frame} -> {new_name}")
            print()

        print(f"Done. Copied and renamed {total} frame(s) into {output_dir}")
        print(f"Log saved to: {log_path}")

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.flush()
        log_file.close()


if __name__ == '__main__':
    main()