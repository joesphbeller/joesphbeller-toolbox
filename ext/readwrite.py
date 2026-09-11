import numpy as np
import os
import json
import inspect
import imageio
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from scipy.interpolate import interp1d
from joblib import Parallel, delayed
from natsort import natsorted
from tqdm import tqdm
from skimage import exposure

# this is a file slightly refactored from joesphbeller/dynamic-oct repository

def read_brightfield_preview(path: str) -> np.ndarray | None:
    """
    Extract the brightfield preview image (VideoImage.data) from a Thorlabs
    .oct file.

    VideoImage.data is stored column-major as 4 interleaved planes
    (B, G, R, A) per the Thorlabs OCTFileGetColoredData.m convention.
    It is decoded here to a uint8 RGB array, dropping the alpha channel.

    Parameters
    ----------
    path : str
        Path to the .oct file.

    Returns
    -------
    np.ndarray or None
        uint8 RGB array of shape (height, width, 3), or None if
        VideoImage.data is not present in the archive.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path {path} does not exist.")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"File {path} is not a valid .oct (ZIP) archive.")

    with zipfile.ZipFile(path, "r") as z:
        members = z.namelist()
        header_name = next(
            (m for m in members if m.lower().endswith("header.xml")), None
        )
        if header_name is None:
            raise ValueError("No Header.xml found inside .oct archive.")
        root = ET.fromstring(z.read(header_name))

        header_dir = os.path.dirname(header_name)
        if header_dir:
            header_dir = header_dir.replace("\\", "/").rstrip("/") + "/"

        video_member = next(
            (m for m in members if m.lower().endswith("videoimage.data")), None
        )
        if video_member is None:
            print("warning: no VideoImage.data found in archive; "
                  "brightfield preview unavailable.")
            return None

        video_raw = z.read(video_member)

        # Dimensions come from the VideoImage <DataFile> spec, matched by
        # byte count; fall back to the typical Thorlabs 648x484 preview.
        n_pixels = len(video_raw) // 4  # 4 bytes per pixel (BGRA)
        size_z, size_x = 648, 484
        for df in root.findall(".//DataFile"):
            text = (df.text or "").strip().replace("\\", "/")
            if not text.lower().endswith("videoimage.data"):
                continue
            sx = int(df.get("SizeX", 0))
            sz = int(df.get("SizeZ", 0))
            bpp = int(df.get("BytesPerPixel", 4))
            if sx > 0 and sz > 0 and sx * sz * bpp == len(video_raw):
                size_x, size_z = sx, sz
            break
        if size_z * size_x != n_pixels:
            # header spec did not match the actual byte count; use the
            # default dimensions if they fit, otherwise fail loudly
            raise ValueError(
                f"VideoImage.data size ({len(video_raw)} bytes) does not "
                f"match expected {size_z}x{size_x} BGRA pixels."
            )

        # Decode column-major (MATLAB convention), planes ordered B,G,R,A
        video = np.frombuffer(video_raw, dtype=np.uint8).reshape(
            (4, size_z, size_x), order="F"
        ).transpose(2, 1, 0)
        return video[:, :, :3][:, :, ::-1]  # drop alpha, BGR -> RGB


def read_thorlabs_oct_spectral(
    path: str,
    start_frame: int = 0,
    end_frame: int | None = None,
    crop=None,
    interactive_crop: bool = False,
    output_dtype: str = 'float32',
    phase_resolved: bool = False,
    n_jobs: int = 1,
    return_brightfield: bool = False,
):
    """
    Reconstruct B-scans from raw spectral data inside a Thorlabs .oct file.
    Thorlabs reconstruction can be found here:
    https://device.report/m/b7338522c5b8a5d794a0842ab6c15c0af54f5ee130b8b9168740036fda838310.pdf
    You can also find processing information in the SpectralRadar code in Program Files of ThorImageOCT
    ie. in C:\\Program Files\\Thorlabs\\SpectralRadar\\Python\\PyProcessing\\ext

    A .oct file is a ZIP archive.  When the raw spectral data is present
    (``Spectral0.data``, ``Spectral1.data``, …), this function reads each
    frame and applies the full Thorlabs processing pipeline:

        1. **Offset correction** – subtract ``OffsetErrors.data``
        2. **DC (background) subtraction** – subtract the mean of the
           apodization A‑lines (first 25 A‑lines in each frame)
        3. **Apodization** – apply regularized Hann window:
           ``raw * Hann / (mean_apo * scale + 1)``
        4. **k‑space re‑sampling** – interpolate from ``Chirp.data``
           sampling positions to a linear grid
        5. **FFT & magnitude** – FFT then take magnitude (and complex values
           when ``phase_resolved=True``)

    The resulting stack shape is ``(T, Y, X)`` for magnitude-only, or
    ``(T, Y, X)`` with complex values when phase‑resolved.

    Parameters
    ----------
    path : str
        Path to the .oct file.
    start_frame : int, default 0
        First frame index to load (inclusive).
    end_frame : int or None, default None
        Last frame index to load (exclusive). If None, load through the
        final frame.
    crop : tuple or None, optional
        Crop in ``(y_start, y_end, x_start, x_end)`` format.
    interactive_crop : bool, default False
        If True, display the first reconstructed frame and prompt for crop
        bounds.
    output_dtype : str, default 'float32'
        Precision of returned data. ``'float32'`` or ``'float64'``.
    phase_resolved : bool, default False
        If True, return complex values (magnitude * exp(1j * phase)).
    n_jobs : int, default 1
        Number of parallel workers. 1 = sequential.
    return_brightfield : bool, default False
        If True, also return the brightfield preview image (VideoImage.data)
        as a uint8 RGB array (None if not present in the archive).

    Returns
    -------
    np.ndarray or tuple
        Reconstructed image stack, shape (n_frames, height, width).
        Complex dtype when phase_resolved=True, else float.
        When return_brightfield=True, returns (images, brightfield).
    """
    # validation
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path {path} does not exist.")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"File {path} is not a valid .oct (ZIP) archive.")
    if not isinstance(start_frame, int) or start_frame < 0:
        raise ValueError("start_frame must be a non‑negative integer")
    if end_frame is not None and not isinstance(end_frame, int):
        raise ValueError("end_frame must be an integer or None")
    if output_dtype not in ('float32', 'float64'):
        raise ValueError("output_dtype must be 'float32' or 'float64'")
    out_dtype = np.float32 if output_dtype == 'float32' else np.float64

    # helper: load a float32 array from a data file inside the zip
    def _load_float32(path_in_zip: str) -> np.ndarray:
        raw = z.read(member_map.get(path_in_zip.replace("\\", "/"), path_in_zip))
        return np.frombuffer(raw, dtype=np.float32)

    # helper: reconstruct a single frame
    def _reconstruct_frame(frame_index: int) -> np.ndarray:
        # Load the spectral frame (uint16, shape: n_spectral_bins × n_alines)
        # The raw data is 12-bit unsigned stored in a 16-bit container
        # (BytesPerPixel=2, RawDataIsSigned=False per Header.xml).
        # Convert to float32 for subsequent arithmetic (offset subtraction
        # produces negative values, division produces fractions).
        spec_path = member_map.get(spectral_paths[frame_index].replace("\\", "/"),
                                   spectral_paths[frame_index])
        raw = z.read(spec_path)
        frame = np.frombuffer(raw, dtype=np.uint16).astype(np.float32).reshape(
            n_spectral_bins, n_alines_total, order="F"
        )

        # Step 1: Offset correction
        frame -= offset_errors[:, np.newaxis]

        # Step 2: DC (background) subtraction – mean of apodization A‑lines
        apodization_spectra = frame[:, :n_apo_alines]  # first 25 A‑lines
        mean_apo = np.mean(apodization_spectra, axis=1)  # (n_spectral_bins,)

        # Step 3: Apodization (includes DC subtraction)
        # Follows Thorlabs algorithm: subtract mean_apo, then apply
        # regularized Hann window: raw * hann / (mean_apo * scale + 1)
        hann = np.hanning(n_spectral_bins)
        scale = np.sum(hann) / np.sum(mean_apo)
        regularized_apo = mean_apo * scale + 1.0
        frame = (frame - mean_apo[:, np.newaxis]) * hann[:, np.newaxis] / regularized_apo[:, np.newaxis]

        # Keep only the scan A‑lines (skip the apodization A‑lines)
        frame = frame[:, n_apo_alines:]  # (n_spectral_bins, n_alines_scan)

        # Step 4: k‑space re‑sampling
        # Chirp.data gives the sampling positions; interpolate to linear grid
        # (matching Thorlabs' LinearResampling algorithm, which uses quadratic)
        lin_k = np.linspace(0, n_spectral_bins - 1, n_spectral_bins)
        interpolator = interp1d(chirp, frame, kind='quadratic', axis=0,
                                fill_value="extrapolate")
        frame_ks = interpolator(lin_k)  # (n_spectral_bins, n_alines_scan)

        # Step 5: FFT → magnitude (and complex values if requested)
        fft_result = np.fft.fft(frame_ks, axis=0)
        # Normalize by sqrt(N) and take the first half (matching Thorlabs'
        # ImageFormation: rescale_to_db divides by sqrt(N), crop_last_dim
        # takes :midpoint).  The DC component (index 0) is kept.
        complex_frame = fft_result[:n_spectral_bins // 2, :] / np.sqrt(n_spectral_bins)
        if phase_resolved:
            return complex_frame
        return np.abs(complex_frame)

    # open archive & parse header.xml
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

        # Determine the directory containing Header.xml — DataFile paths
        # in the XML are relative to this directory.
        header_dir = os.path.dirname(header_name)  # e.g. "" or "260422_IRCard_test"
        if header_dir:
            header_dir = header_dir.replace("\\", "/")
            if not header_dir.endswith("/"):
                header_dir += "/"

        # Collect all DataFile specs
        specs = []
        for df in root.findall(".//DataFile"):
            info = dict(df.attrib)
            raw_path = df.text.strip() if df.text else ""
            # Normalize Windows backslashes → forward slashes for zipfile
            normalized = raw_path.replace("\\", "/")
            # Prepend header directory so the path is relative to the archive root
            info["_path"] = header_dir + normalized
            specs.append(info)

        # Find spectral (Raw) data files by their paths inside the zip
        raw_specs = [s for s in specs if s.get("Type") == "Raw"]
        if not raw_specs:
            raise ValueError(
                "No spectral data files (Type='Raw') found in Header.xml."
            )
        spectral_paths = [s["_path"] for s in raw_specs]
        # Sort by the numeric index in the filename (Spectral0, Spectral1, …)
        spectral_paths = natsorted(spectral_paths)
        n_frames_total = len(spectral_paths)

        # Derive dimensions from the first spectral spec
        s0 = raw_specs[0]
        n_spectral_bins = int(s0.get("SizeZ", 0))   # 2048
        n_alines_total  = int(s0.get("SizeX", 0))   # 1025
        n_apo_alines    = int(s0.get("ApoRegionEnd0", 25))
        n_alines_scan   = n_alines_total - n_apo_alines  # 1000

        if n_spectral_bins == 0:
            raise ValueError("Invalid spectral dimensions in Header.xml.")

        # Validate frame range
        if end_frame is None:
            end_frame = n_frames_total
        if not (0 <= start_frame < end_frame <= n_frames_total):
            raise ValueError(
                f"Invalid frame window: start_frame={start_frame}, "
                f"end_frame={end_frame}, total_frames={n_frames_total}"
            )
        n_frames = end_frame - start_frame

        # load calibration data
        def _find_calib(calib_name: str) -> np.ndarray | None:
            """Find a calibration file by exact name (case-insensitive)."""
            for s in specs:
                if s.get("Type") == "Real" and s["_path"].lower().endswith(calib_name.lower()):
                    return _load_float32(s["_path"])
            return None

        chirp = _find_calib("Chirp.data")
        if chirp is None:
            raise ValueError("Chirp.data not found in .oct archive.")
        if len(chirp) != n_spectral_bins:
            raise ValueError(
                f"Chirp.data length {len(chirp)} != SizeZ {n_spectral_bins}"
            )

        offset_errors = _find_calib("OffsetErrors.data")
        if offset_errors is None:
            raise ValueError("OffsetErrors.data not found in .oct archive.")

        # preview first frame for interactive crop
        preview = _reconstruct_frame(start_frame)
        preview_mag = np.abs(preview) if phase_resolved else preview

        if interactive_crop:
            try:
                import matplotlib.pyplot as plt
            except ImportError as exc:
                raise ImportError(
                    "matplotlib is required for interactive cropping"
                ) from exc
            was_interactive = plt.isinteractive()
            if was_interactive:
                plt.ioff()

            preview_disp = 20 * np.log10(np.maximum(preview_mag, 1e-12))
            print("Close the preview window, then enter crop bounds.")
            fig, ax = plt.subplots(figsize=(12, 8))
            h, w = preview_disp.shape
            ax.imshow(preview_disp, cmap='gray', aspect='equal',
                      interpolation='nearest', extent=(0, w, h, 0))
            ax.set_title('First reconstructed frame (spectral)')
            ax.set_xlabel('x / A‑line index')
            ax.set_ylabel('z index')
            fig.colorbar(ax.images[0], ax=ax, label='dB')
            fig.tight_layout()
            plt.show(block=True)
            if was_interactive:
                plt.ion()

            x_crop = input(
                f"Enter X crop as start,end [default: 0,{preview_mag.shape[1]}]: "
            ).strip()
            y_crop = input(
                f"Enter Y crop as start,end [default: 0,{preview_mag.shape[0]}]: "
            ).strip()
            xs = tuple(map(int, x_crop.split(','))) if x_crop else (0, preview_mag.shape[1])
            ys = tuple(map(int, y_crop.split(','))) if y_crop else (0, preview_mag.shape[0])
            crop = (ys[0], ys[1], xs[0], xs[1])

        if crop is None:
            crop = (0, preview_mag.shape[0], 0, preview_mag.shape[1])
        y_start, y_end, x_start, x_end = crop
        if not (0 <= y_start < y_end <= preview_mag.shape[0] and
                0 <= x_start < x_end <= preview_mag.shape[1]):
            raise ValueError("Crop bounds out of range.")

        y_size = y_end - y_start
        x_size = x_end - x_start

        # allocate output
        if phase_resolved:
            complex_dtype = np.complex64 if output_dtype == 'float32' else np.complex128
            images = np.empty((n_frames, y_size, x_size), dtype=complex_dtype)
        else:
            images = np.empty((n_frames, y_size, x_size), dtype=out_dtype)

        def store_frame(fi: int) -> None:
            result = _reconstruct_frame(start_frame + fi)
            images[fi] = result[y_start:y_end, x_start:x_end].astype(images.dtype)

        # process all frames
        if n_jobs == 1:
            for fi in tqdm(range(n_frames), desc="Reconstructing spectral frames",
                           unit="frame"):
                store_frame(fi)
        else:
            Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(store_frame)(fi) for fi in range(n_frames)
            )

        if return_brightfield:
            return images, read_brightfield_preview(path)
        return images


def read_thorlabs_oct_intensity(
    path: str,
    start_frame: int = 0,
    end_frame: int | None = None,
    crop=None,
    interactive_crop: bool = False,
    output_dtype: str = 'float32',
    return_brightfield: bool = False,
):
    """
    Load B-scans from the pre-processed Intensity.data inside a Thorlabs
    .oct file.

    Intensity.data is a single float32 member stored in dB scale
    (dB = 20*log10(magnitude), the same convention used for display
    throughout this package).  It is converted to linear magnitude here:

        linear = 10 ** (intensity_db / 20)

    so the returned data has linear magnitude scale and can be mixed with
    output from :func:`read_thorlabs_oct_spectral` and :func:`read_dats`.

    Frame geometry comes from the ``<DataFile>`` entry for Intensity.data in
    Header.xml: SizeY (B-scans), SizeX (A-lines), SizeZ (depth).  Each frame
    is rotated 90 degrees clockwise (matching ThorImage display orientation
    and the spectral reader's output convention), giving (T, Y, X) with
    Y = depth, X = A-lines.

    Parameters
    ----------
    path : str
        Path to the .oct file.
    start_frame : int, default 0
        First frame index to load (inclusive).
    end_frame : int or None, default None
        Last frame index to load (exclusive). If None, load through the
        final frame.
    crop : tuple or None, optional
        Crop in ``(y_start, y_end, x_start, x_end)`` format.
    interactive_crop : bool, default False
        If True, display the first frame (dB scaled) and prompt for crop
        bounds.
    output_dtype : str, default 'float32'
        Precision of returned data. ``'float32'`` or ``'float64'``.
    return_brightfield : bool, default False
        If True, also return the brightfield preview image (VideoImage.data)
        as a uint8 RGB array (None if not present in the archive).

    Returns
    -------
    np.ndarray or tuple
        Linear-scale intensity stack, shape (n_frames, height, width).
        When return_brightfield=True, returns (images, brightfield).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path {path} does not exist.")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"File {path} is not a valid .oct (ZIP) archive.")
    if not isinstance(start_frame, int) or start_frame < 0:
        raise ValueError("start_frame must be a non-negative integer")
    if end_frame is not None and not isinstance(end_frame, int):
        raise ValueError("end_frame must be an integer or None")
    if output_dtype not in ('float32', 'float64'):
        raise ValueError("output_dtype must be 'float32' or 'float64'")
    out_dtype = np.float32 if output_dtype == 'float32' else np.float64

    with zipfile.ZipFile(path, "r") as z:
        members = z.namelist()
        header_name = next(
            (m for m in members if m.lower().endswith("header.xml")), None
        )
        if header_name is None:
            raise ValueError("No Header.xml found inside .oct archive.")
        root = ET.fromstring(z.read(header_name))

        # DataFile paths in the XML are relative to the Header.xml directory.
        header_dir = os.path.dirname(header_name)
        if header_dir:
            header_dir = header_dir.replace("\\", "/").rstrip("/") + "/"

        # Find Intensity.data by scanning archive members directly (the
        # Header.xml DataFile paths don't always match member names), then
        # match its Header.xml spec by byte count for dimensions.
        intensity_member = next(
            (m for m in members if m.lower().endswith("intensity.data")), None
        )
        if intensity_member is None:
            raise ValueError("No Intensity.data found in archive.")
        raw = z.read(intensity_member)

        n_bytes = len(raw)
        ispec = None
        for df in root.findall(".//DataFile"):
            size_x = int(df.get("SizeX", 0))
            size_z = int(df.get("SizeZ", 0))
            size_y = int(df.get("SizeY", 1))
            bpp = int(df.get("BytesPerPixel", 1))
            if size_x * size_z * size_y * bpp == n_bytes:
                ispec = df
                break
        if ispec is None:
            raise ValueError(
                "Could not match Intensity.data to a Header.xml spec "
                f"({n_bytes} bytes)."
            )

        # Dimensions per the header spec: SizeY = B-scans, SizeX = A-lines,
        # SizeZ = depth (same convention as the ref OMERO import script).
        n_bscans = int(ispec.get("SizeY", 1))
        n_alines = int(ispec.get("SizeX", 0))
        n_depth = int(ispec.get("SizeZ", 0))
        if n_alines == 0 or n_depth == 0:
            raise ValueError(
                "Intensity.data dimensions in Header.xml are invalid."
            )

        stack_db = np.frombuffer(raw, dtype=np.float32).reshape(
            n_bscans, n_alines, n_depth
        )
        # Rotate each frame 90 degrees clockwise to match ThorImage display
        # orientation, giving (T, depth, alines).
        stack_db = np.rot90(stack_db, k=-1, axes=(1, 2))

        if interactive_crop:
            try:
                import matplotlib.pyplot as plt
            except ImportError as exc:
                raise ImportError(
                    "matplotlib is required for interactive cropping"
                ) from exc
            was_interactive = plt.isinteractive()
            if was_interactive:
                plt.ioff()

            preview = stack_db[0]
            h, w = preview.shape
            print("Close the preview window, then enter crop bounds.")
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(preview, cmap='gray', aspect='equal',
                      interpolation='nearest', extent=(0, w, h, 0))
            ax.set_title('First frame (Intensity.data, dB)')
            ax.set_xlabel('x / A-line index')
            ax.set_ylabel('z index')
            fig.colorbar(ax.images[0], ax=ax, label='dB')
            fig.tight_layout()
            plt.show(block=True)
            if was_interactive:
                plt.ion()

            x_crop = input(f"Enter X crop as start,end [default: 0,{w}]: ").strip()
            y_crop = input(f"Enter Y crop as start,end [default: 0,{h}]: ").strip()
            xs = tuple(map(int, x_crop.split(','))) if x_crop else (0, w)
            ys = tuple(map(int, y_crop.split(','))) if y_crop else (0, h)
            crop = (ys[0], ys[1], xs[0], xs[1])

        if crop is None:
            crop = (0, stack_db.shape[1], 0, stack_db.shape[2])
        y_start, y_end, x_start, x_end = crop
        if not (0 <= y_start < y_end <= stack_db.shape[1] and
                0 <= x_start < x_end <= stack_db.shape[2]):
            raise ValueError("Crop bounds out of range.")

        if end_frame is None:
            end_frame = n_bscans
        if not (0 <= start_frame < end_frame <= n_bscans):
            raise ValueError(
                f"Invalid frame window: start_frame={start_frame}, "
                f"end_frame={end_frame}, total_frames={n_bscans}"
            )

        # Intensity.data is dB = 20*log10(magnitude), so magnitude is
        # 10**(dB/20).  Convert in the requested precision.
        linear = np.power(10.0, stack_db.astype(out_dtype) / 20.0)
        images = linear[start_frame:end_frame,
                        y_start:y_end, x_start:x_end].copy()
        del linear, stack_db

        if return_brightfield:
            return images, read_brightfield_preview(path)
        return images


def read_dats(
    path: str,
    start_frame: int = 0,
    end_frame: int | None = None,
    crop=None,
    interactive_crop: bool = False,
    output_dtype: str = 'float32',
    phase_resolved: bool = False,
    n_jobs: int = 1,
) -> np.ndarray:
    """
    Load SD-OCT data from a folder of numbered `.dat` files.

    This function reconstructs B-scans from raw uint8 fringes using the
    acquisition `.cfg` and `.spectrum` files in the same folder.
    Frames are loaded sequentially (natural sort order) to preserve time order.

    Notes
    -----
    - This loader expects one `.cfg` and one `.spectrum` file in `path`.
        - If `phase_resolved=False`, reconstructed stack shape is `(T, Y, X)`
            with real (magnitude) values.
        - If `phase_resolved=True`, reconstructed stack shape is `(T, Y, X)`
            with complex values (magnitude * exp(1j * phase)).
        - Output is linear-scale FFT magnitude (and complex values when requested), not dB.
    - Image that is shown on preview for interactive cropping is dB scaled and histogram equalized

    Parameters
    ----------
    path : str
        Path to folder containing .dat files, with a numerated suffix
    start_frame : int, default 0
        First frame index to load (inclusive).
    end_frame : int or None, default None
        Last frame index to load (exclusive). If None, load through the final frame.
    crop : tuple or None, optional
        Crop in (y_start, y_end, x_start, x_end) format.
        If None, no cropping is applied unless `interactive_crop=True`.
    interactive_crop : bool, default False
        If True, display the first reconstructed frame and prompt for crop bounds.
    output_dtype : str, default 'float32'
        Precision of returned data. Supported values: 'float32', 'float64'.
    phase_resolved : bool, default False
        If True, return complex values (magnitude * exp(1j * phase)).
    n_jobs : int, default 1
        Number of parallel workers used to reconstruct frames after crop bounds
        are known. Use 1 for sequential execution.

    Returns
    -------
    np.ndarray
        Reconstructed image stack, shape (n_frames, height, width).
        Complex dtype when phase_resolved=True, else float.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path {path} does not exist.")

    if not os.path.isdir(path):
        raise ValueError(f"Path {path} is not a directory.")

    filenames = natsorted([f for f in os.listdir(path) if f.endswith(".dat")])

    if not filenames:
        raise ValueError(f"No .dat files found in {path}")

    n_total_frames = len(filenames)
    if not isinstance(start_frame, int) or start_frame < 0:
        raise ValueError("start_frame must be a non-negative integer")
    if end_frame is None:
        end_frame = n_total_frames
    if not isinstance(end_frame, int):
        raise ValueError("end_frame must be an integer or None")
    if not (0 <= start_frame < end_frame <= n_total_frames):
        raise ValueError(
            f"Invalid frame window: start_frame={start_frame}, end_frame={end_frame}, "
            f"total_frames={n_total_frames}"
        )

    filenames = filenames[start_frame:end_frame]

    # Drop all-zero glitch frames (software glitches can write frames of
    # pure zeros, which produce -inf/NaN downstream in dB scaling and
    # registration). To keep the scan cheap on large datasets, first read
    # only a small sample per file: any nonzero byte means the frame is
    # good, so the full file is read only when the sample is all zeros.
    # Dropping shifts the timing of later frames, so warn loudly with the
    # original indices.
    zero_frame_indices = []
    for index, fname in enumerate(filenames):
        dat_path = os.path.join(path, fname)
        with open(dat_path, 'rb') as f:
            sample = f.read(64*1024) # small, light read of file, just 64 KB
        if sample and not any(sample):
            raw = np.fromfile(dat_path, dtype=np.uint8)
            if raw.size and not raw.any():
                zero_frame_indices.append(index)
    if zero_frame_indices:
        original_indices = [start_frame + i for i in zero_frame_indices]
        print(
            f"warning: dropping {len(zero_frame_indices)} all-zero glitch "
            f"frame(s) at original indices {original_indices}. "
            f"Frames after each drop shift earlier in time accordingly."
        )
        filenames = [
            fname for i, fname in enumerate(filenames)
            if i not in set(zero_frame_indices)
        ]
        if not filenames:
            raise ValueError(
                "All frames in the requested window are all-zero glitch frames."
            )

    cfg_files = [f for f in os.listdir(path) if f.endswith('.cfg')]
    if not cfg_files:
        raise ValueError(f"No .cfg file found in {path}")
    if len(cfg_files) > 1:
        raise ValueError(f"Expected one .cfg file in {path}, found {len(cfg_files)}")

    spectrum_files = [f for f in os.listdir(path) if f.endswith('.spectrum')]
    if not spectrum_files:
        raise ValueError(f"No .spectrum file found in {path}")
    if len(spectrum_files) > 1:
        raise ValueError(f"Expected one .spectrum file in {path}, found {len(spectrum_files)}")

    # Parse cfg file.
    cfg_dict = {}
    with open(os.path.join(path, cfg_files[0]), 'r') as file:
        for line in file:
            if '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip().strip('"')
            if value.isdigit():
                cfg_dict[key] = int(value)
            else:
                try:
                    cfg_dict[key] = float(value)
                except ValueError:
                    cfg_dict[key] = value

    if 'Acquisition Window Height' not in cfg_dict or 'Acquisition Window Width' not in cfg_dict:
        raise ValueError("Missing 'Acquisition Window Height' or 'Acquisition Window Width' in .cfg file")

    acq_height = int(cfg_dict['Acquisition Window Height'])
    acq_width = int(cfg_dict['Acquisition Window Width'])

    spectrum = np.loadtxt(os.path.join(path, spectrum_files[0]))
    if spectrum.ndim != 1 or spectrum.shape[0] != acq_width:
        raise ValueError(
            "Spectrum length must match Acquisition Window Width in cfg. "
            f"Got len(spectrum)={spectrum.shape[0]} and width={acq_width}."
        )

    # k-space interpolation setup.
    k_space = 2 * np.pi / spectrum
    new_ks = k_space[0] - np.arange(len(k_space)) * (k_space[0] - k_space[-1]) / (len(k_space) - 1)
    hann_window = np.hanning(len(k_space))
    hann_rep_matrix = np.tile(hann_window, (acq_height, 1))

    def reconstruct_frame(dat_path: str) -> np.ndarray:
        raw_fringes = np.fromfile(dat_path, dtype=np.uint8).reshape(acq_height, acq_width)
        interpolate_func = interp1d(k_space, raw_fringes, kind='linear', axis=1, fill_value="extrapolate")
        linear_k_space_fringes = interpolate_func(new_ks)
        fft_result = np.fft.fft(linear_k_space_fringes.T * hann_rep_matrix.T, axis=0)
        complex_frame = fft_result[1:len(spectrum) // 2, :]
        if phase_resolved:
            return complex_frame
        else:
            return np.abs(complex_frame)

    # Preview first frame for optional interactive crop selection.
    preview = reconstruct_frame(os.path.join(path, filenames[0]))
    preview_mag = np.abs(preview) if phase_resolved else preview

    if interactive_crop:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError("matplotlib is required for interactive cropping") from exc

        # Ensure show() blocks even if global interactive mode is enabled.
        was_interactive = plt.isinteractive()
        if was_interactive:
            plt.ioff()

        # Display a db-scaled preview for visibility only; returned data stays linear.
        preview_disp = 20*np.log10(np.maximum(preview_mag, 1e-12))

        print("Close the preview window, then enter crop bounds.")
        fig, ax = plt.subplots(figsize=(12, 8))
        height, width = preview_disp.shape[0], preview_disp.shape[1]
        extent = (0, width, height, 0)
        ax.imshow(preview_disp, cmap='gray', aspect='equal', interpolation='nearest', extent=extent)
        ax.set_title('First reconstructed frame')
        ax.set_xticks(np.arange(0, width, max(1, width // 20)))
        ax.set_yticks(np.arange(0, height, max(1, height // 20)))
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('x / A-line index')
        ax.set_ylabel('z index')
        cbar = fig.colorbar(ax.images[0], ax=ax)
        cbar.set_label('dB')
        fig.tight_layout()
        plt.show(block=True)

        if was_interactive:
            plt.ion()

        # Always start with full-frame defaults; ignore any passed crop argument.
        default_x_start, default_y_start = 0, 0
        default_x_end, default_y_end = preview_mag.shape[1], preview_mag.shape[0]

        x_crop = input(
            f"Enter X crop as start,end [default: {default_x_start},{default_x_end}]: "
        ).strip()
        y_crop = input(
            f"Enter Y crop as start,end [default: {default_y_start},{default_y_end}]: "
        ).strip()

        if x_crop:
            x_start, x_end = map(int, x_crop.split(','))
        else:
            x_start, x_end = default_x_start, default_x_end

        if y_crop:
            y_start, y_end = map(int, y_crop.split(','))
        else:
            y_start, y_end = default_y_start, default_y_end

        crop = (y_start, y_end, x_start, x_end)

    # Apply crop: either from interactive prompt (above) or from the passed parameter.
    if crop is None:
        crop = (0, preview_mag.shape[0], 0, preview_mag.shape[1])

    y_start, y_end, x_start, x_end = crop
    if not (0 <= y_start < y_end <= preview_mag.shape[0] and 0 <= x_start < x_end <= preview_mag.shape[1]):
        raise ValueError("Crop bounds are out of range for reconstructed frame shape")

    if output_dtype == 'float32':
        dtype = np.complex64 if phase_resolved else np.float32
    elif output_dtype == 'float64':
        dtype = np.complex128 if phase_resolved else np.float64
    else:
        raise ValueError("output_dtype must be 'float32' or 'float64'")

    n_output_frames = len(filenames)
    y_size = y_end - y_start
    x_size = x_end - x_start

    images = np.empty((n_output_frames, y_size, x_size), dtype=dtype)

    def store_frame(frame_index: int, dat_path: str) -> None:
        frame_linear = reconstruct_frame(dat_path)
        images[frame_index] = frame_linear[y_start:y_end, x_start:x_end].astype(dtype)

    if n_jobs == 1:
        for frame_index, fname in enumerate(tqdm(filenames, desc="Reconstructing .dat frames", unit="frame")):
            store_frame(frame_index, os.path.join(path, fname))
    else:
        Parallel(n_jobs=n_jobs, prefer="threads")(delayed(store_frame)(frame_index, os.path.join(path, fname)) for frame_index, fname in enumerate(tqdm(filenames, desc="Reconstructing .dat frames", unit="frame")))

    return images


def detect_reader(path: str | Path) -> str | None:
    """Return the name of the reader that applies to path, or None.

    Checks are cheap (no data is loaded). Directories containing both .dat
    and tiff files resolve to 'dats' by priority.
    """
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() == ".oct" or zipfile.is_zipfile(str(path)):
            # Decide between the spectral and intensity readers cheaply by
            # scanning the archive's member names (no data is loaded):
            # prefer spectral when raw spectra are present, fall back to
            # Intensity.data otherwise.
            names = zipfile.ZipFile(str(path)).namelist()
            has_intensity = any(m.lower().endswith("intensity.data")
                                for m in names)
            has_spectral = any(m.lower().endswith("spectral0.data")
                               for m in names)
            if has_intensity and not has_spectral:
                return "thorlabs_intensity"
            return "thorlabs_spectral"
        if path.suffix.lower() in (".tif", ".tiff"):
            return "tiff_stack"
    elif path.is_dir():
        names = os.listdir(path)
        if any(f.endswith(".dat") for f in names):
            return "dats"
        tiff_files = [f for f in names if f.endswith((".tif", ".tiff"))]
        if tiff_files:
            # a folder holding a single tiff is treated as a volumetric stack
            return "tiff_stack" if len(tiff_files) == 1 else "tiffs"
    return None


def count_frames(data_path: str | Path, input_type: str | None = None) -> int:
    """Return the total number of frames in a dataset without loading it.

    Cheap frame-count helper used by :func:`build_movie_memmap` so we can
    pre-allocate the on-disk movie before streaming frames in chunks.

    Parameters
    ----------
    data_path : str or Path
        Path to the data directory (dats) or .oct file (thorlabs_spectral).
    input_type : str or None
        One of ``'dats'`` or ``'thorlabs_spectral'``. If None, the type is
        auto-detected from the path.

    Returns
    -------
    int
        Total number of frames.
    """
    data_path = Path(data_path)
    if input_type is None:
        input_type = detect_reader(data_path)
        if input_type is None:
            raise ValueError(f"Could not detect input type for {data_path}")
    if input_type == "dats":
        if not data_path.is_dir():
            raise ValueError(
                f"Data path must be a directory for input_type='dats': {data_path}"
            )
        filenames = natsorted([f for f in os.listdir(data_path) if f.endswith(".dat")])
        if not filenames:
            raise ValueError(f"No .dat files found in {data_path}")
        return len(filenames)
    elif input_type == "thorlabs_spectral":
        if not data_path.is_file():
            raise ValueError(
                f"Data path must be a .oct file for input_type='thorlabs_spectral': {data_path}"
            )
        if not zipfile.is_zipfile(str(data_path)):
            raise ValueError(f"File {data_path} is not a valid .oct (ZIP) archive.")
        with zipfile.ZipFile(str(data_path), "r") as z:
            members = z.namelist()
            header_name = next(
                (m for m in members if m.lower().endswith("header.xml")), None
            )
            if header_name is None:
                raise ValueError("No Header.xml found inside .oct archive.")
            root = ET.fromstring(z.read(header_name))

            # Determine the directory containing Header.xml — DataFile paths
            # in the XML are relative to this directory.
            header_dir = os.path.dirname(header_name)  # e.g. "" or "260422_IRCard_test"
            if header_dir:
                header_dir = header_dir.replace("\\", "/")
                if not header_dir.endswith("/"):
                    header_dir += "/"

            # Collect all Raw (spectral) DataFile specs from Header.xml
            raw_specs = []
            for df in root.findall(".//DataFile"):
                if df.attrib.get("Type") != "Raw" or not df.text:
                    continue
                raw_path = df.text.strip().replace("\\", "/")
                raw_specs.append(header_dir + raw_path)

        # Count only the spectral files that are physically present in the
        # archive.  This matches what read_thorlabs_oct_spectral can actually
        # read, and handles partial test files where some Spectral*.data
        # members have been removed.
        present = [p for p in raw_specs if p in set(z.namelist())]
        if not present:
            raise ValueError("No spectral data files found inside .oct archive.")
        return len(present)
    else:
        raise ValueError(f"Unknown input_type: {input_type}")


def build_movie_memmap(
    data_path: str | Path,
    memmap_path: str | Path,
    input_type: str | None = None,
    crop=None,
    output_dtype: str = "float64",
    n_jobs: int = 1,
    chunk_size: int = 1000, # Frames per chunk
    phase_resolved: bool = False,
) -> None:
    """Reconstruct a full movie directly to an on-disk .npy memmap in chunks.

    The full volume is never held in RAM: frames are reconstructed chunk-by-
    chunk (``chunk_size`` frames at a time) using :func:`read_dats` or
    :func:`read_thorlabs_oct_spectral` and written straight into a memory-mapped
    .npy file.  The resulting file can be opened later with
    ``np.load(path, mmap_mode="r")`` so downstream window-processing can read
    slices without loading the volume.

    The memmap always contains LINEAR magnitude data -- never dB scaled.
    Callers that want dB scaling apply it on their per-window slices.
    When ``phase_resolved=True``, the memmap contains complex values
    (magnitude * exp(1j * phase)) with a complex dtype.

    Parameters
    ----------
    data_path : str or Path
        Path to a folder of .dat files (``input_type='dats'``) or a .oct file
        (``input_type='thorlabs_spectral'``).
    input_type : str or None
        One of ``'dats'``, ``'thorlabs_spectral'``, ``'tiffs'``, or
        ``'tiff_stack'``. If None, the type is auto-detected from the path.
        Tiff inputs are already reconstructed, so they are saved to the
        memmap as-is (crop is not applied).
    memmap_path : str or Path
        Destination .npy path.  Will be created/overwritten.
    crop : tuple or None, optional
        Crop ``(y_start, y_end, x_start, x_end)`` applied per chunk.
    output_dtype : str, default 'float64'
        Precision of the stored memmap and the per-chunk reconstruction.
    n_jobs : int, default 1
        Workers used by the underlying reader for each chunk.
    chunk_size : int, default 1000
        Number of frames reconstructed per chunk.
    phase_resolved : bool, default False
        If True, store complex values (magnitude * exp(1j * phase)) in the
        memmap instead of real magnitude values.

    Returns
    -------
    None
        The memmap file is created at ``memmap_path``.
    """
    data_path = Path(data_path)
    memmap_path = Path(str(memmap_path).replace(".npy", "") + ".npy")

    if input_type is None:
        input_type = detect_reader(data_path)
        if input_type is None:
            raise ValueError(f"Could not detect input type for {data_path}")
    if input_type == "dats":
        reader = read_dats
    elif input_type == "thorlabs_spectral":
        reader = read_thorlabs_oct_spectral
    elif input_type in ("tiffs", "tiff_stack"):
        # tiffs are already reconstructed, so crop/frame-range kwargs cannot
        # be applied (read_auto drops them with a warning) — save as-is
        loaded = read_auto(str(data_path), hint=input_type)
        np.save(str(memmap_path), np.asarray(loaded))
        return
    else:
        raise ValueError(f"Unknown input_type: {input_type}")

    n_frames_total = count_frames(data_path, input_type)
    if n_frames_total == 0:
        raise ValueError("No frames found in the data path.")

    # For .dat input, read_dats drops all-zero glitch frames, so chunks can
    # come back shorter than requested. Scan once up front to size the
    # memmap to the good-frame count (same cheap sampled check as read_dats)
    # and warn once with the full list of dropped indices.
    n_dropped_total = 0
    if input_type == "dats":
        all_filenames = natsorted(
            [f for f in os.listdir(data_path) if f.endswith(".dat")]
        )
        dropped_original_indices = []
        for original_index, fname in enumerate(all_filenames):
            dat_path = os.path.join(data_path, fname)
            with open(dat_path, 'rb') as f:
                sample = f.read(64*1024) # small, light read of file, just 64 KB
            if sample and not any(sample):
                raw = np.fromfile(dat_path, dtype=np.uint8)
                if raw.size and not raw.any():
                    dropped_original_indices.append(original_index)
        n_dropped_total = len(dropped_original_indices)
        if n_dropped_total:
            print(
                f"warning: dropping {n_dropped_total} all-zero glitch "
                f"frame(s) at original indices {dropped_original_indices}. "
                f"Frames after each drop shift earlier in time accordingly."
            )
    n_frames_output = n_frames_total - n_dropped_total

    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    # Remove any existing file so the writer starts clean
    if memmap_path.exists():
        memmap_path.unlink()

    # Reconstruct the first chunk to learn the per-frame (height, width)
    first_end = min(chunk_size, n_frames_total)
    first_chunk = reader(
        str(data_path),
        start_frame=0,
        end_frame=first_end,
        crop=crop,
        interactive_crop=False,
        output_dtype=output_dtype,
        phase_resolved=phase_resolved,
        n_jobs=n_jobs,
    )
    first_arr = np.asarray(first_chunk)
    if first_arr.ndim != 3:
        raise ValueError(
            f"Expected (frames, height, width) movie, got shape {first_arr.shape}"
        )
    n_frames_chunk, height, width = first_arr.shape

    # Choose the memmap dtype: complex when phase_resolved, else the requested real dtype
    if phase_resolved:
        memmap_dtype = np.complex64 if output_dtype == 'float32' else np.complex128
    else:
        memmap_dtype = np.dtype(output_dtype)

    # Create the memmap and stream every chunk into it
    mm = np.lib.format.open_memmap(
        str(memmap_path),
        mode="w+",
        dtype=memmap_dtype,
        shape=(n_frames_output, height, width),
    )
    try:
        # Write each chunk at a running output position so dropped glitch
        # frames leave no gaps in the memmap.
        write_pos = 0
        mm[write_pos:write_pos + n_frames_chunk] = first_arr
        write_pos += n_frames_chunk
        del first_chunk, first_arr
        if first_end < n_frames_total:
            for chunk_start in tqdm(
                range(first_end, n_frames_total, chunk_size),
                desc="Building movie memmap",
                unit="chunk",
            ):
                chunk_end = min(chunk_start + chunk_size, n_frames_total)
                chunk = reader(
                    str(data_path),
                    start_frame=chunk_start,
                    end_frame=chunk_end,
                    crop=crop,
                    interactive_crop=False,
                    output_dtype=output_dtype,
                    phase_resolved=phase_resolved,
                    n_jobs=n_jobs,
                )
                chunk_arr = np.asarray(chunk)
                mm[write_pos:write_pos + chunk_arr.shape[0]] = chunk_arr
                write_pos += chunk_arr.shape[0]
                del chunk, chunk_arr
        mm.flush()
    finally:
        # Close the writer so workers can open the file read-only (Windows-safe)
        del mm
        import gc
        gc.collect()

    if not memmap_path.exists() or memmap_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to save movie to {memmap_path}")


def read_tiffs(path: str, endpoint: int | bool = False) -> np.ndarray:
    """
    Load data from a folder of numbered TIFF files.

    Parameters
    ----------
    path : str
        Path to folder containing TIFF files, with a numerated suffix
    endpoint
        If true, stops reading in the files at a certain number (helpful for if you already anticipate trimming)

    Returns
    -------
    np.ndarray
        Image stack, shape (n_frames, height, width).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path {path} does not exist.")

    if not os.path.isdir(path):
        raise ValueError(f"Path {path} is not a directory.")

    filenames = natsorted([f for f in os.listdir(path)
                           if f.endswith(".tiff") or f.endswith(".tif")])

    if not filenames:
        raise ValueError(f"No TIFF files found in {path}")

    images = []
    for fname in tqdm(filenames, desc="Loading TIFF images", unit="image"):
        frame = imageio.imread(os.path.join(path, fname))
        images.append(frame)
        if endpoint and len(images) == endpoint:
            break

    image_stack = np.stack(images, axis=0)

    return image_stack


def save_tiff_stack(array: np.ndarray, path: str, array_name: str = None) -> None:
    """
    Save a 3D numpy array as a multi-frame TIFF file.

    Parameters
    ----------
    array : np.ndarray
        3D array to save (frames x height x width)
    path : str
        Directory path or full file path to save the TIFF file
    array_name : str, optional
        Name to use for the file (e.g., 'std_3d'). If not provided and path is a directory,
        defaults to 'output'

    """
    if array.ndim != 3:
        raise ValueError("Input array must be 3D (frames x height x width).")

    # Ensure path has .tif extension
    if not path.endswith(('.tif', '.tiff')):
        # If array_name provided, use it; otherwise use 'output'
        name = array_name if array_name else 'output'
        path = f"{path}/{name}.tif"

    # Check for negative values or values requiring additional precision
    if np.any(array < 0) or np.any(array % 1 != 0) or np.any(array > np.iinfo(np.uint16).max):
        imageio.mimwrite(path, array.astype(np.float32))
        print(f"Saved TIFF stack to {path} (as float32 due to negative values or additional precision)")
    else:
        imageio.mimwrite(path, array.astype(np.uint16))
        print(f"Saved TIFF stack to {path} (as uint16)")


def read_tiff_stack(path: str) -> np.ndarray:
    """
    Load data from a single multi-frame TIFF file or a folder containing one.

    Parameters
    ----------
    path : str
        Path to multi-frame TIFF file, or path to folder containing a single TIFF file

    Returns
    -------
    np.ndarray
        Image stack, shape (n_frames, height, width).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path {path} does not exist.")

    # If path is a directory, look for a single TIFF file in it
    if os.path.isdir(path):
        tiff_files = natsorted([f for f in os.listdir(path)
                                if f.endswith(".tiff") or f.endswith(".tif")])
        if not tiff_files:
            raise ValueError(f"No TIFF files found in directory {path}")
        if len(tiff_files) > 1:
            raise ValueError(f"Expected a single TIFF file in directory {path}, found {len(tiff_files)}")
        path = os.path.join(path, tiff_files[0])

    # Read the TIFF stack file
    with imageio.get_reader(path) as reader:
        frames = []
        n_frames = reader.get_length()
        for frame in tqdm(reader, desc="Loading TIFF frames",
                         unit="frame", total=n_frames):
            frames.append(frame)
        image_stack = np.stack(frames, axis=0)

    return image_stack


def save_data(data: np.ndarray, path: str, meta: dict | None = None) -> None:
    """
    Save a numpy array (and optional metadata dict) to disk.

    Saves the array in a compressed .npz file and any metadata as a .json
    file alongside it. Arrays nested inside meta are stored in the .npz with
    a 'meta_' prefix.

    Parameters
    ----------
    data : np.ndarray
        Array to save
    path : str
        Path to save files (without extension). Will create path.npz and,
        if meta is given, path.json
    meta : dict or None, optional
        Metadata dict to save alongside the data

    """
    arrays_to_save = {'data': data}
    if meta:
        for key, value in meta.items():
            if isinstance(value, np.ndarray):
                arrays_to_save[f'meta_{key}'] = value

    np.savez_compressed(f'{path}.npz', **arrays_to_save)

    # Save non-array metadata to .json
    if meta:
        save_dict = {
            'meta': {k: v for k, v in meta.items() if not isinstance(v, np.ndarray)}
        }
        with open(f'{path}.json', 'w') as f:
            json.dump(save_dict, f, indent=2, default=str)

    print(f"Saved data to {path}.npz" + (" and .json" if meta else ""))


def load_data(path: str, with_meta: bool = False) -> np.ndarray | tuple:
    """
    Load a numpy array (and optionally metadata) saved by :func:`save_data`.

    Parameters
    ----------
    path : str
        Path to saved files (without extension). Will load from path.npz and,
        if present, path.json
    with_meta : bool, default False
        If True, also return the metadata dict (empty dict if no .json exists).

    Returns
    -------
    np.ndarray or tuple
        The loaded array, or (array, meta_dict) when with_meta=True.

    """
    if not os.path.exists(f'{path}.npz'):
        raise FileNotFoundError(f"Could not find {path}.npz")

    arrays = np.load(f'{path}.npz', allow_pickle=True)
    data = arrays['data']

    if not with_meta:
        return data

    meta = {}
    if os.path.exists(f'{path}.json'):
        with open(f'{path}.json', 'r') as f:
            saved_dict = json.load(f)
            meta = saved_dict.get('meta', {})

    # Add array metadata back from .npz
    for key in arrays.files:
        if key.startswith('meta_'):
            meta[key[5:]] = arrays[key]  # remove 'meta_' prefix

    return data, meta


# reader name -> function, used by read_auto (names double as hint values)
_READERS = {
    "dats": read_dats,
    "thorlabs_spectral": read_thorlabs_oct_spectral,
    "thorlabs_intensity": read_thorlabs_oct_intensity,
    "tiffs": read_tiffs,
    "tiff_stack": read_tiff_stack,
}


def read_auto(path: str, hint: str | None = None, **kwargs) -> np.ndarray:
    """
    Read data from path with the first reader that applies, returning a
    plain numpy array.

    Readers are tried in the order dats -> thorlabs_spectral -> tiffs ->
    tiff_stack, skipping any that do not apply to path (see detect_reader).
    If `hint` is given (one of those reader names), it is tried first, which
    is useful for ambiguous folders (e.g. a directory with both .dat and tiff
    files). Keyword arguments are forwarded to each reader, dropping any it
    does not accept (a warning is printed when a requested argument is
    dropped, ie. crop cannot be applied to tiff input).

    To know which reader handled a path without loading it, use
    :func:`detect_reader` directly.

    Parameters
    ----------
    path : str
        Path to a .oct file, a folder of .dat files, a folder of tiff
        files, or a single multi-frame tiff file.
    hint : str or None
        Reader name to try first. One of 'dats', 'thorlabs_spectral',
        'thorlabs_intensity', 'tiffs', 'tiff_stack'.
    **kwargs
        Forwarded to the underlying reader (filtered per reader).

    Returns
    -------
    np.ndarray
        Loaded image stack, shape (n_frames, height, width).

    """
    reader_names = list(_READERS)
    if hint is not None:
        if hint not in reader_names:
            raise ValueError(f"Unknown hint '{hint}'. Expected one of {reader_names}")
        reader_names.remove(hint)
        reader_names.insert(0, hint)

    failures = []
    for name in reader_names:
        if detect_reader(path) != name:
            continue
        reader = _READERS[name]
        # drop kwargs this reader does not accept
        accepted = inspect.signature(reader).parameters
        dropped = [k for k in kwargs if k not in accepted]
        if dropped:
            print(f"warning: '{name}' reader does not support {dropped}; ignoring them")
        reader_kwargs = {k: v for k, v in kwargs.items() if k in accepted}
        try:
            return reader(str(path), **reader_kwargs)
        except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
            failures.append(f"{name}: {exc}")

    raise ValueError(
        f"Could not read {path} with any known reader. Attempts:\n  "
        + "\n  ".join(failures)
    )