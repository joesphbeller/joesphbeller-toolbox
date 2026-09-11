import os
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from scipy.interpolate import interp1d
import tifffile
import argparse
from tqdm import tqdm
from natsort import natsorted
from multiprocessing import Pool

# Enable multithreading for NumPy operations (FFT, linear algebra)
# Set to 2-4 threads per process when running multiple processes in parallel
def thread_setup(cores: str = '1'):
    os.environ['OMP_NUM_THREADS'] = cores
    os.environ['MKL_NUM_THREADS'] = cores
    os.environ['OPENBLAS_NUM_THREADS'] = cores
    os.environ['NUMEXPR_NUM_THREADS'] = cores

def parse_header(path):
    """Parse Header.xml inside a Thorlabs .oct (ZIP) archive.

    Returns a dict with:
      - specs: list of DataFile attribute dicts with normalized '_path' keys
      - spectral_paths: natsorted paths of the raw spectral members
      - n_spectral_bins, n_alines_total, n_apo_alines, n_alines_scan
      - bytes_per_frame: raw byte size of one spectral frame
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path {path} does not exist.")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"File {path} is not a valid .oct (ZIP) archive.")

    with zipfile.ZipFile(path, "r") as z:
        members = z.namelist()
        # member names may use backslashes (windows-written archives) while
        # header paths use forward slashes, so normalize when looking up
        member_map = {m.replace("\\", "/"): m for m in members}
        header_name = next(
            (m for m in members if m.lower().endswith("header.xml")), None
        )
        if header_name is None:
            raise ValueError("No Header.xml found inside .oct archive.")
        root = ET.fromstring(z.read(header_name))

        # DataFile paths in the XML are relative to the Header.xml directory
        header_dir = os.path.dirname(header_name)
        if header_dir:
            header_dir = header_dir.replace("\\", "/")
            if not header_dir.endswith("/"):
                header_dir += "/"

        specs = []
        for df in root.findall(".//DataFile"):
            info = dict(df.attrib)
            raw_path = df.text.strip() if df.text else ""
            info["_path"] = header_dir + raw_path.replace("\\", "/")
            specs.append(info)

        raw_specs = [s for s in specs if s.get("Type") == "Raw"]
        spectral_paths = natsorted([s["_path"] for s in raw_specs])
        # keep only members physically present in the archive
        spectral_paths = [p for p in spectral_paths if p in member_map]

        if not spectral_paths:
            return {'specs': specs, 'spectral_paths': [], 'member_map': member_map}

        s0 = raw_specs[0]
        n_spectral_bins = int(s0.get("SizeZ", 0))
        n_alines_total = int(s0.get("SizeX", 0))
        n_apo_alines = int(s0.get("ApoRegionEnd0", 25))
        n_alines_scan = n_alines_total - n_apo_alines
        if n_spectral_bins == 0 or n_alines_total == 0:
            raise ValueError("Invalid spectral dimensions in Header.xml.")

        return {
            'specs': specs,
            'spectral_paths': spectral_paths,
            'member_map': member_map,
            'n_spectral_bins': n_spectral_bins,
            'n_alines_total': n_alines_total,
            'n_apo_alines': n_apo_alines,
            'n_alines_scan': n_alines_scan,
            'bytes_per_frame': n_spectral_bins * n_alines_total * 2,  # uint16
        }

def load_calibration(path, header):
    """Load Chirp.data and OffsetErrors.data from the .oct archive."""
    def _find_calib(z, specs, member_map, calib_name):
        for s in specs:
            if s.get("Type") == "Real" and s["_path"].lower().endswith(calib_name.lower()):
                raw = z.read(member_map.get(s["_path"], s["_path"]))
                return np.frombuffer(raw, dtype=np.float32)
        return None

    with zipfile.ZipFile(path, "r") as z:
        chirp = _find_calib(z, header['specs'], header['member_map'], "Chirp.data")
        if chirp is None:
            raise ValueError("Chirp.data not found in .oct archive.")
        if len(chirp) != header['n_spectral_bins']:
            raise ValueError(
                f"Chirp.data length {len(chirp)} != SizeZ {header['n_spectral_bins']}"
            )
        offset_errors = _find_calib(z, header['specs'], header['member_map'], "OffsetErrors.data")
        if offset_errors is None:
            raise ValueError("OffsetErrors.data not found in .oct archive.")
    return chirp, offset_errors

def reconstruct_frame(raw_frame, cfg):
    """Reconstruct one B-scan from a raw uint16 spectral frame.

    Follows the Thorlabs pipeline:
      1. offset correction (subtract OffsetErrors.data)
      2. DC subtraction (mean of the first n_apo_alines A-lines)
      3. regularized Hann apodization: raw * hann / (mean_apo * scale + 1)
      4. k-space re-sampling from Chirp.data positions to a linear grid
      5. FFT, keep first half, normalize by sqrt(N)

    Returns linear magnitude, shape (n_spectral_bins // 2, n_alines_scan).
    """
    n_spectral_bins = cfg['n_spectral_bins']
    n_apo_alines = cfg['n_apo_alines']

    frame = raw_frame.astype(np.float32)

    # step 1: offset correction
    frame -= cfg['offset_errors'][:, np.newaxis]

    # step 2: DC (background) subtraction - mean of apodization A-lines
    mean_apo = np.mean(frame[:, :n_apo_alines], axis=1)

    # step 3: regularized Hann apodization
    hann = np.hanning(n_spectral_bins)
    scale = np.sum(hann) / np.sum(mean_apo)
    regularized_apo = mean_apo * scale + 1.0
    frame = (frame - mean_apo[:, np.newaxis]) * hann[:, np.newaxis] / regularized_apo[:, np.newaxis]

    # keep only the scan A-lines (skip the apodization A-lines)
    frame = frame[:, n_apo_alines:]

    # step 4: k-space re-sampling (quadratic, matching Thorlabs LinearResampling)
    lin_k = np.linspace(0, n_spectral_bins - 1, n_spectral_bins)
    interpolator = interp1d(cfg['chirp'], frame, kind='quadratic', axis=0,
                            fill_value="extrapolate")
    frame_ks = interpolator(lin_k)

    # step 5: FFT -> magnitude, first half, normalized by sqrt(N)
    fft_result = np.fft.fft(frame_ks, axis=0)
    complex_frame = fft_result[:n_spectral_bins // 2, :] / np.sqrt(n_spectral_bins)
    return np.abs(complex_frame)

def apply_scaling(image, scaling):
    """Apply the requested scaling to a linear magnitude frame."""
    if scaling == 'db':
        return 20 * np.log10(np.maximum(image, 1e-12))
    return image

def optimize(path, header, cfg, scaling):
    """Reconstruct the first frame and prompt the user for crop bounds."""
    spectral_paths = header['spectral_paths']
    first_member = header['member_map'][spectral_paths[0]]

    with zipfile.ZipFile(path, "r") as z:
        raw = z.read(first_member)
    raw_frame = np.frombuffer(raw, dtype=np.uint16).reshape(
        header['n_spectral_bins'], header['n_alines_total'], order="F")

    print(f"Processing {os.path.basename(spectral_paths[0])} to determine crop parameters...")
    print("Exit the visualization window to continue with cropping inputs.\n")

    image = reconstruct_frame(raw_frame, cfg)
    if scaling == 'db':
        image = 20 * np.log10(np.maximum(image, 1e-12))

    # display image for user
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 8))
    plt.imshow(image, cmap='gray')
    plt.colorbar()
    plt.title('First frame for crop optimization')
    plt.xlabel('X axis')
    plt.ylabel('Y axis')
    plt.show()

    x_crop = input("Enter integer values separated by comma to crop X-axis (e.g., 50,400), or press Enter to skip: ")
    if x_crop:
        x_start, x_end = map(int, x_crop.split(','))
    else:
        x_start, x_end = 0, image.shape[1]

    y_crop = input("Enter integer values separated by comma to crop Y-axis (e.g., 50,400), or press Enter to skip: ")
    if y_crop:
        y_start, y_end = map(int, y_crop.split(','))
    else:
        y_start, y_end = 0, image.shape[0]

    return (y_start, y_end, x_start, x_end)

def process_single_frame(args):
    """Reconstruct one spectral frame from in-memory raw bytes and save as TIFF.

    Designed for parallel execution within a chunk.
    """
    (raw_bytes, cfg, scaling, dtype, crop_params,
     save_path, save_filename, counter, num_digits) = args

    n_spectral_bins = cfg['n_spectral_bins']
    n_alines_total = cfg['n_alines_total']
    raw_frame = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(
        n_spectral_bins, n_alines_total, order="F")

    image = reconstruct_frame(raw_frame, cfg)
    if scaling == 'db':
        image = 20 * np.log10(np.maximum(image, 1e-12))
    image = image.astype(dtype)

    y_start, y_end, x_start, x_end = crop_params
    image = image[y_start:y_end, x_start:x_end]

    tifffile.imwrite(os.path.join(save_path, f'{save_filename}_image_{counter:0{num_digits}d}.tiff'), image)
    return counter

def process_spectral(path, header, cfg, scaling, dtype, crop_params, save_path,
                     chunk_frames, num_processes):
    """Read spectral frames from the .oct archive in whole-frame chunks and
    process each chunk in parallel, saving every frame as a TIFF."""
    spectral_paths = header['spectral_paths']
    member_map = header['member_map']
    n_frames = len(spectral_paths)
    save_filename = os.path.splitext(os.path.basename(path))[0]
    num_digits = len(str(n_frames))

    bytes_per_frame = header['bytes_per_frame']
    chunk_bytes = chunk_frames * bytes_per_frame
    print(f"\n{bytes_per_frame / 1e6:.1f} MB/frame, chunk of {chunk_frames} frames "
          f"= {chunk_bytes / 1e9:.2f} GB per chunk, {n_frames} frames total")

    print(f"\nProcessing {n_frames} frames in chunks of {chunk_frames} "
          f"with {num_processes} processes...")
    counter = 0
    with Pool(processes=num_processes) as pool:
        with tqdm(total=n_frames, desc="Processing frames", unit="frame",
                  dynamic_ncols=True) as pbar:
            for chunk_start in range(0, n_frames, chunk_frames):
                chunk_end = min(chunk_start + chunk_frames, n_frames)
                # read this chunk's raw members (serial zip access)
                chunk_raw = []
                with zipfile.ZipFile(path, "r") as z:
                    for member in spectral_paths[chunk_start:chunk_end]:
                        chunk_raw.append(z.read(member_map[member]))
                # reconstruct and save in parallel
                process_args = [
                    (chunk_raw[i], cfg, scaling, dtype, crop_params,
                     save_path, save_filename, chunk_start + i, num_digits)
                    for i in range(len(chunk_raw))
                ]
                list(pool.imap(process_single_frame, process_args))
                pbar.update(len(chunk_raw))
                del chunk_raw

    print(f"Saved TIFF series with {n_frames} frames\n")
    return save_filename, n_frames

def process_intensity(path, scaling, dtype, crop_params, save_path):
    """Fallback: read pre-processed Intensity.data (dB) and save each frame
    as a TIFF. No FFT work, so frames are written sequentially."""
    with zipfile.ZipFile(path, "r") as z:
        members = z.namelist()
        intensity_member = next(
            (m for m in members if m.lower().endswith("intensity.data")), None)
        if intensity_member is None:
            raise ValueError("No Intensity.data found in archive.")
        raw = z.read(intensity_member)

        # match the Header.xml spec by byte count for dimensions
        root = ET.fromstring(z.read(next(
            m for m in members if m.lower().endswith("header.xml"))))
        ispec = None
        for df in root.findall(".//DataFile"):
            size_x = int(df.get("SizeX", 0))
            size_z = int(df.get("SizeZ", 0))
            size_y = int(df.get("SizeY", 1))
            bpp = int(df.get("BytesPerPixel", 1))
            if size_x * size_z * size_y * bpp == len(raw):
                ispec = df
                break
        if ispec is None:
            raise ValueError(
                f"Could not match Intensity.data to a Header.xml spec ({len(raw)} bytes).")

        n_bscans = int(ispec.get("SizeY", 1))
        n_alines = int(ispec.get("SizeX", 0))
        n_depth = int(ispec.get("SizeZ", 0))

    # Intensity.data is dB = 20*log10(magnitude); reshape and rotate each
    # frame 90 degrees clockwise to match ThorImage display orientation
    stack_db = np.frombuffer(raw, dtype=np.float32).reshape(n_bscans, n_alines, n_depth)
    stack_db = np.rot90(stack_db, k=-1, axes=(1, 2))

    save_filename = os.path.splitext(os.path.basename(path))[0]
    num_digits = len(str(n_bscans))
    y_start, y_end, x_start, x_end = crop_params

    print(f"\nProcessing {n_bscans} intensity frames sequentially...")
    for i in tqdm(range(n_bscans), desc="Processing frames", unit="frame",
                  dynamic_ncols=True):
        frame = stack_db[i]
        if scaling == 'linear':
            # dB = 20*log10(magnitude), so magnitude = 10**(dB/20)
            frame = np.power(10.0, frame.astype(dtype) / 20.0)
        else:
            frame = frame.astype(dtype)
        frame = frame[y_start:y_end, x_start:x_end]
        tifffile.imwrite(os.path.join(save_path, f'{save_filename}_image_{i:0{num_digits}d}.tiff'), frame)

    print(f"Saved TIFF series with {n_bscans} frames\n")
    return save_filename, n_bscans

def export(save_path, save_filename, save_modes, loops):
    """Create a TIFF stack from the TIFF series if requested, then remove
    the series files if 'tiff_series' is not in save_modes."""
    tiff_files = natsorted([f for f in os.listdir(save_path)
                            if f.startswith(f'{save_filename}_image_') and f.endswith('.tiff')])

    if 'tiff_stack' in save_modes:
        print("Creating TIFF stack from series...")
        tiff_stack_path = os.path.join(save_path, f'{save_filename}_image_stack.tiff')
        images = []
        for tiff_file in tqdm(tiff_files, desc="Loading images", unit="image"):
            images.append(tifffile.imread(os.path.join(save_path, tiff_file)))
        tifffile.imwrite(tiff_stack_path, np.array(images))
        print(f"Saved TIFF stack with {loops} frames\n")

    if 'tiff_series' not in save_modes:
        print("Removing temporary TIFF series files...")
        for tiff_file in tqdm(tiff_files, desc="Cleaning up", unit="file"):
            os.remove(os.path.join(save_path, tiff_file))
        print("Cleanup complete")

def process_and_save(path, scaling, dtype, save_modes, save_path, chunk_frames, num_processes):
    """Read a Thorlabs .oct file in whole-frame chunks, reconstruct B-scans
    in parallel, and save as a TIFF series (plus optional stack)."""
    header = parse_header(path)

    if header['spectral_paths']:
        # spectral read (preferred: raw reconstruction, parallelizable)
        chirp, offset_errors = load_calibration(path, header)
        cfg = {
            'n_spectral_bins': header['n_spectral_bins'],
            'n_alines_total': header['n_alines_total'],
            'n_apo_alines': header['n_apo_alines'],
            'chirp': chirp,
            'offset_errors': offset_errors,
        }

        # step 1: optimize. get crop parameters from first frame
        crop_params = optimize(path, header, cfg, scaling)

        # step 2: process. chunked reads + parallel reconstruction
        save_filename, loops = process_spectral(path, header, cfg, scaling, dtype,
                                                crop_params, save_path,
                                                chunk_frames, num_processes)
    else:
        # intensity fallback (pre-processed, sequential)
        print("No spectral data found; falling back to Intensity.data...")
        # get frame shape from the intensity data for the crop prompt
        with zipfile.ZipFile(path, "r") as z:
            members = z.namelist()
            intensity_member = next(
                (m for m in members if m.lower().endswith("intensity.data")), None)
            if intensity_member is None:
                raise ValueError("No Intensity.data found in archive.")
            raw = z.read(intensity_member)
            root = ET.fromstring(z.read(next(
                m for m in members if m.lower().endswith("header.xml"))))
        ispec = None
        for df in root.findall(".//DataFile"):
            size_x = int(df.get("SizeX", 0))
            size_z = int(df.get("SizeZ", 0))
            size_y = int(df.get("SizeY", 1))
            bpp = int(df.get("BytesPerPixel", 1))
            if size_x * size_z * size_y * bpp == len(raw):
                ispec = df
                break
        if ispec is None:
            raise ValueError(
                f"Could not match Intensity.data to a Header.xml spec ({len(raw)} bytes).")
        n_alines = int(ispec.get("SizeX", 0))
        n_depth = int(ispec.get("SizeZ", 0))

        # prompt for crop using the first intensity frame (already dB)
        import matplotlib.pyplot as plt
        stack_db = np.frombuffer(raw, dtype=np.float32).reshape(
            int(ispec.get("SizeY", 1)), n_alines, n_depth)
        preview = np.rot90(stack_db[0], k=-1)
        plt.figure(figsize=(10, 8))
        plt.imshow(preview, cmap='gray')
        plt.colorbar(label='dB')
        plt.title('First frame for crop optimization (Intensity.data, dB)')
        plt.xlabel('X axis')
        plt.ylabel('Y axis')
        plt.show()

        x_crop = input("Enter integer values separated by comma to crop X-axis (e.g., 50,400), or press Enter to skip: ")
        if x_crop:
            x_start, x_end = map(int, x_crop.split(','))
        else:
            x_start, x_end = 0, preview.shape[1]
        y_crop = input("Enter integer values separated by comma to crop Y-axis (e.g., 50,400), or press Enter to skip: ")
        if y_crop:
            y_start, y_end = map(int, y_crop.split(','))
        else:
            y_start, y_end = 0, preview.shape[0]
        crop_params = (y_start, y_end, x_start, x_end)
        del stack_db, raw

        save_filename, loops = process_intensity(path, scaling, dtype,
                                                 crop_params, save_path)

    # step 3: export. create stack if requested, cleanup series if needed
    export(save_path, save_filename, save_modes, loops)

def main(path, save_modes, scaling, dtype, chunk_frames, num_threads, num_processes, save_path=None):
    # step 1: determine output directory, defaulting to a 'tiffs' folder next to the .oct file
    if save_path is None:
        save_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                                 os.path.splitext(os.path.basename(path))[0] + '_tiffs')
    if os.path.exists(save_path):
        print(f"WARNING: {save_path} already exists!")
        print("\nTo continue, you must either:")
        print(f"  1. Rename the existing '{os.path.basename(save_path)}' directory, OR")
        print(f"  2. Delete the existing '{os.path.basename(save_path)}' directory")
        print("\nThis check ensures you don't accidentally overwrite existing data.")
        sys.exit(1)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Path {path} does not exist.")

    # start timing
    start_time = time.time()

    # step 2: setup
    thread_setup(str(num_threads))
    os.makedirs(save_path)

    # step 3: process and save
    process_and_save(path, scaling, dtype, save_modes, save_path, chunk_frames, num_processes)

    # print total execution time
    elapsed_time = time.time() - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = elapsed_time % 60

    if hours > 0:
        print(f"Total execution time: {hours}h {minutes}m {seconds:.2f}s")
    elif minutes > 0:
        print(f"Total execution time: {minutes}m {seconds:.2f}s")
    else:
        print(f"Total execution time: {seconds:.2f}s")

if __name__ == "__main__":
    # Define arguments: path to .oct file, save mode, scaling, dtype, chunking
    # RawDescriptionHelpFormatter keeps the epilog line breaks intact when shown via -h
    parser = argparse.ArgumentParser(
        description='Read a Thorlabs .oct file in whole-frame chunks and save reconstructed '
                    'B-scans as a raw (unnormalized) TIFF series. Spectral data is preferred '
                    '(parallel reconstruction); falls back to Intensity.data if no spectral '
                    'members are present. Depending on save_modes, will: (1) leave the TIFF '
                    'series in the directory (if "tiff_series" in save_modes), (2) convert the '
                    'series into a TIFF stack (if "tiff_stack" in save_modes), and (3) remove '
                    'the TIFF series if "tiff_series" is NOT in save_modes (cleanup).',
        epilog='examples:\n'
               '  # basic usage: TIFF series only, all other options use defaults\n'
               '  python SDOCT_read_OCT_write_TIFF.py /path/to/data.oct\n'
               '\n'
               '  # TIFF series + TIFF stack, linear scaling, float64\n'
               '  python SDOCT_read_OCT_write_TIFF.py /path/to/data.oct --save_modes tiff_series tiff_stack --scaling linear --dtype float64\n'
               '\n'
               '  # TIFF stack only (series removed after stacking), 100-frame chunks\n'
               '  python SDOCT_read_OCT_write_TIFF.py /path/to/data.oct --save_modes tiff_stack --chunk_frames 100\n'
               '\n'
               '  # save outputs to a custom location\n'
               '  python SDOCT_read_OCT_write_TIFF.py /path/to/data.oct --save_path /path/to/output',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', type=str, help='Path to the Thorlabs .oct file.')
    parser.add_argument('--save_modes', nargs='+', default=['tiff_stack'],
                        choices=['tiff_series', 'tiff_stack'],
                        help='One or more save modes (e.g., --save_modes tiff_series tiff_stack)')
    parser.add_argument('--scaling', type=str, default='db', choices=['db', 'linear'],
                        help='Scaling applied to saved TIFFs: db (20*log10 magnitude) or linear (raw magnitude). default: db')
    parser.add_argument('--dtype', type=str, default='float32', choices=['float32', 'float64'],
                        help='Data type of saved TIFFs. default: float32')
    parser.add_argument('--chunk_frames', type=int, default=250,
                        help='Number of whole frames read from the archive per chunk. '
                             'Memory use is chunk_frames * bytes_per_frame (printed at startup). default: 250')
    parser.add_argument('--num_threads', type=int, default=1, help='Number of threads for NumPy operations per process (default: 1)')
    parser.add_argument('--num_processes', type=int, default=4, help='Number of parallel processes for frame processing (default: 4)')
    parser.add_argument('--save_path', type=str, default=None,
                        help='Output directory for TIFFs (default: <oct_dir>/<oct_name>_tiffs)')
    args = parser.parse_args()
    main(args.path, args.save_modes, args.scaling, args.dtype, args.chunk_frames,
         args.num_threads, args.num_processes, args.save_path)