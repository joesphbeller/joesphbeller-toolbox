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
import concurrent.futures
import datetime
import os
import re
import shutil
import sys

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False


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


def copy_one_dat(src, dst):
    """Copy a single dat file. Returns (src, dst) on success.

    Copies to a temporary file first, then atomically renames into place,
    so a failed copy never leaves a partial file under the final name.
    """
    tmp = f"{dst}.partial"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return (src, dst)


def find_spectrum_file(source_dir):
    """Return the path of the .spectrum file in source_dir, or None.

    Sorts matches naturally so the result is deterministic if multiple exist.
    """
    matches = sorted((f for f in os.listdir(source_dir) if f.endswith('.spectrum')),
                  key=natural_key)
    if matches:
        return os.path.join(source_dir, matches[0])
    return None


def find_cfg_template(source_dir):
    """Return the path of an .imaq.cfg file in source_dir, or None.

    Sorts matches naturally so the result is deterministic if multiple exist.
    """
    matches = sorted((f for f in os.listdir(source_dir) if f.endswith('.imaq.cfg')),
                  key=natural_key)
    if matches:
        return os.path.join(source_dir, matches[0])
    return None


def create_cfg(output_dir, spectrum_path, template_path=None):
    """Create frame0000000.imaq.cfg in output_dir.

    If template_path is provided, use it as the base (preserving acquisition
    settings like window height/width). Otherwise, fall back to a minimal
    template with 'Unknown'/0 placeholders (the example cfg only showed the
    minimum fields that must be present). The Spectrum file path is always
    updated to point at the copied spectrum file, and the creation
    date/time are refreshed.
    """
    now = datetime.datetime.now()
    creation_date = now.strftime('%a, %b %d, %Y')
    # '%-I' (no leading zero) is Unix-only; strip the zero manually for Windows compat
    creation_time = now.strftime('%I:%M %p').lstrip('0')

    if template_path and os.path.isfile(template_path):
        with open(template_path, 'r') as f:
            lines = f.read().splitlines()
    else:
        # Minimal fallback template — the example cfg only showed the required
        # fields, so fill string fields with "Unknown" and numeric fields with 0
        # (keeps them parseable as integers) when no source template exists.
        lines = [
            '[HISTORY]',
            'OS Name = "Unknown"',
            'Application Name = "Unknown"',
            'LabView version = "Unknown"',
            'Creation Date = "Unknown"',
            'Creation Time = "Unknown"',
            'Comments = ""',
            'OCTLib DLL name = "Unknown"',
            'OCTLib DLL version = "Unknown"',
            '',
            '[IMAQ]',
            'Interface Name = "Unknown"',
            'Acquisition Window Height = 0',
            'Acquisition Window Width = 0',
            'Pixel Depth = 0',
            'Frame timeout (ms) = 0',
            'Spectrum file path = ""',
        ]

    # Update creation date/time and spectrum path.
    # If the template lacks a Spectrum file path line, append one so the
    # output cfg always points at the copied spectrum file.
    has_spectrum_line = any(line.startswith('Spectrum file path') for line in lines)
    out_lines = []
    for line in lines:
        if line.startswith('Creation Date'):
            out_lines.append(f'Creation Date = "{creation_date}"')
        elif line.startswith('Creation Time'):
            out_lines.append(f'Creation Time = "{creation_time}"')
        elif line.startswith('Spectrum file path'):
            out_lines.append(f'Spectrum file path = "{spectrum_path}"')
        else:
            out_lines.append(line)
    if not has_spectrum_line:
        out_lines.append(f'Spectrum file path = "{spectrum_path}"')

    cfg_path = os.path.join(output_dir, 'frame0000000.imaq.cfg')
    with open(cfg_path, 'w') as f:
        f.write('\n'.join(out_lines) + '\n')
    return cfg_path


def main():
    parser = argparse.ArgumentParser(
        description='Stitch (copy + sequentially rename) .dat frame files from the directories '
                    'listed in stitch_order.txt into the same directory as the txt file. '
                    'Original files are never modified or moved; existing files are never overwritten. '
                    'A timestamped log file is written to the output directory. '
                    'Copies are parallelized at the individual dat level.'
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
    parser.add_argument('--workers', type=int, default=os.cpu_count(),
                        help='Number of parallel copy workers. Defaults to the number of CPU cores.')
    args = parser.parse_args()

    output_dir = os.path.abspath(args.path)
    if not os.path.isdir(output_dir):
        sys.exit(f"ERROR: directory does not exist: {output_dir}")

    if args.workers < 1:
        sys.exit(f"ERROR: --workers must be >= 1 (got {args.workers})")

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
        print(f"Workers:             {args.workers}")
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

        # --- Pre-compute the full list of (src, dst) copy tasks in stitched order ---
        # Each dat's destination filename is fully determined by its global index,
        # so every copy is independent and can be parallelized at the dat level.
        copy_tasks = []  # list of (src, dst)
        total = 0
        for src_dir, frames in dir_frames:
            print(f"{src_dir}: {len(frames)} frame(s)")
            for frame in frames:
                total += 1
                new_name = f"{prefix}{total:0{counter_width}d}{suffix}"
                dst = os.path.join(output_dir, new_name)
                src = os.path.join(src_dir, frame)
                copy_tasks.append((src, dst))
            print()

        # --- Pre-flight check: refuse to overwrite any existing destination ---
        # Also catch leftover '.partial' files from a previously interrupted run.
        existing = [dst for _, dst in copy_tasks if os.path.exists(dst)]
        partials = [dst for _, dst in copy_tasks if os.path.exists(f"{dst}.partial")]
        if existing or partials:
            if existing:
                sys.exit(
                    f"ERROR: refusing to overwrite {len(existing)} existing file(s), e.g.:\n"
                    f"  {existing[0]}\n"
                    "Remove the existing stitched files (or use a fresh output directory) and re-run."
                )
            sys.exit(
                f"ERROR: found {len(partials)} leftover '.partial' file(s) from a previous run, e.g.:\n"
                f"  {partials[0]}.partial\n"
                "Remove them (or use a fresh output directory) and re-run."
            )

        # --- Copy all dats in parallel (dat-level) ---
        print(f"Copying {total} frame(s) with {args.workers} worker(s)...")
        results = []
        copy_error = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(copy_one_dat, src, dst): (src, dst)
                       for src, dst in copy_tasks}
            if _HAS_TQDM:
                # tqdm writes to the real stdout (console only), not the log file
                for future in tqdm(concurrent.futures.as_completed(futures),
                                   total=total, desc='Stitching dats', unit='dat',
                                   file=original_stdout):
                    src, dst = futures[future]
                    try:
                        result = future.result()
                    except Exception as e:
                        copy_error = f"ERROR: failed to copy {src} -> {dst}: {e}"
                        # Cancel remaining futures so we don't wait for all of them
                        for f in futures:
                            f.cancel()
                        break
                    results.append(result)
            else:
                # Fallback: simple counter if tqdm is not installed
                done = 0
                for future in concurrent.futures.as_completed(futures):
                    src, dst = futures[future]
                    try:
                        result = future.result()
                    except Exception as e:
                        copy_error = f"ERROR: failed to copy {src} -> {dst}: {e}"
                        for f in futures:
                            f.cancel()
                        break
                    results.append(result)
                    done += 1
                    if done % 1000 == 0 or done == total:
                        print(f"  {done}/{total} copied", file=original_stdout)
        if copy_error:
            sys.exit(copy_error)

        # Sort results back into stitched order for the log.
        # Use an order map rather than list.index() to keep this O(n log n)
        # for large runs (e.g. 100k+ dats).
        order_map = {task: i for i, task in enumerate(copy_tasks)}
        results.sort(key=lambda pair: order_map[pair])

        # --- Copy the .spectrum file from the first directory ---
        # NOTE: This is arbitrary — the .spectrum files should be identical across
        # all directories, so we just take the one from the first directory in
        # stitched order (respecting --reverse).
        # IMPORTANT: The spectrum file is located by scanning the source directory
        # for the actual '.spectrum' file created with the dataset. The 'Spectrum
        # file path' entry in the .cfg files references the path on the acquisition
        # computer (e.g. F:\\Joesph\\...) and is NOT reliable for locating the file
        # to copy, so it is never consulted here.
        spectrum_src = find_spectrum_file(first_dir)
        if spectrum_src is None:
            sys.exit(f"ERROR: no .spectrum file found in {first_dir}")
        spectrum_dst = os.path.join(output_dir, 'frame0000000.spectrum')
        if os.path.exists(spectrum_dst):
            sys.exit(f"ERROR: refusing to overwrite existing file: {spectrum_dst}")
        shutil.copy2(spectrum_src, spectrum_dst)
        print(f"Copied spectrum file: {spectrum_src} -> {spectrum_dst}")

        # --- Create the .cfg file ---
        # Use an existing .imaq.cfg from the first directory as a template if
        # present (preserves acquisition settings); otherwise use the hardcoded
        # fallback template.
        cfg_template = find_cfg_template(first_dir)
        if cfg_template:
            print(f"Using .cfg template from: {cfg_template}")
        else:
            print("No .imaq.cfg found in first directory; using built-in template.")
        cfg_path = create_cfg(output_dir, spectrum_dst, template_path=cfg_template)
        print(f"Created config file: {cfg_path}")

        # --- Print the copy log in stitched order ---
        print()
        print("Copy log (in stitched order):")
        for src, dst in results:
            print(f"  {src} -> {dst}")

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