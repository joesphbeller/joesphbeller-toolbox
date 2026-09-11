'''
Interactive python script for screening OCT samples of interest.

Loads a single chosen frame from an oct dataset. Multiple formats are supported.

Run cell-by-cell in an interactive environment (jupyter qtconsole, spyder,
or vscode interactive window).
'''
# %% imports (run once per session)
import sys
import importlib
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# %% config: edit these, then run the load cell below 
path = ['/Volumes/Larina-Lab/Avery/hFT_OCT_rawdata/20260402_Ampulla_BCM87731/20260326_BCM87731_size1000x1024_fov2x3.55_px2x3p46_1000frames_1.oct',
        '/Volumes/Larina-Lab/Avery/hFT_OCT_rawdata/20260402_Ampulla_BCM87731/20260326_BCM87731_size1000x1024_fov2x3.55_px2x3p46_1000frames_2.oct',
        '/Volumes/Larina-Lab/Avery/hFT_OCT_rawdata/20260402_Ampulla_BCM87731/20260326_BCM87731_size1000x1024_fov2x3.55_px2x3p46_1000frames_3.oct',
        '/Volumes/Larina-Lab/Avery/hFT_OCT_rawdata/20260402_Ampulla_BCM87731/20260326_BCM87731_size1000x1024_fov2x3.55_px2x3p46_1000frames_4.oct',
        '/Volumes/Larina-Lab/Avery/hFT_OCT_rawdata/20260402_Ampulla_BCM87731/20260326_BCM87731_size1000x1024_fov2x3.55_px2x3p46_1000frames_5.oct']
file_type = 'tl_spectra'  # choose from tl_intensity, tl_spectra, dat, tiffs, tiff_stack
brightfield = True          # only used for .oct input
frame_n = 100               # frame index to display
# display tuning
db_range = (10, 65)         # (min, max) dB window for the OCT frame



# make ext/ importable regardless of where the session was started
sys.path.insert(0, str(Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()))
from ext import readwrite as rw
#importlib.reload(rw)  # pick up edits made during an interactive session

# map script file_type names to read_auto hints
HINTS = {
    'tl_intensity': 'thorlabs_intensity',
    'tl_spectra': 'thorlabs_spectral',
    'dat': 'dats',
    'tiffs': 'tiffs',
    'tiff_stack': 'tiff_stack',
}

def load_frame(path, file_type, frame_n, brightfield=False):
    """
    Load a single frame (plus optional brightfield) as numpy arrays.

    Only loads the requested frame window from disk, so this stays fast
    even for large acquisitions.

    Returns
    -------
    frame : np.ndarray
        2D linear-magnitude (or linear-complex) frame.
    brightfield_img : np.ndarray or None
        uint8 RGB brightfield preview, or None when unavailable.
    """
    hint = HINTS[file_type]

    # readers that support single-frame windows: fetch just the one frame
    kwargs = dict(start_frame=frame_n, end_frame=frame_n + 1)
    if hint in ('thorlabs_intensity', 'thorlabs_spectral'):
        kwargs['return_brightfield'] = brightfield
    elif brightfield:
        print('note: brightfield is only available for .oct input; ignoring.')

    result = rw.read_auto(path, hint=hint, **kwargs)

    if brightfield and hint in ('thorlabs_intensity', 'thorlabs_spectral'):
        stack, brightfield_img = result
    else:
        stack, brightfield_img = result, None

    return stack[0], brightfield_img

def to_db(frame):
    """Convert a linear-magnitude frame to dB for display."""
    return 20 * np.log10(np.maximum(np.abs(frame), 1e-12))

# %% load and display
for file in path:
    print(f'loading frame {frame_n} from {Path(file).name} ({file_type})...')
    frame, brightfield_img = load_frame(file, file_type, frame_n, brightfield)
    print(f'frame shape: {frame.shape}, dtype: {frame.dtype}')

    if brightfield:
        n_panels = 2 if brightfield_img is not None else 1
        fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
        axes = np.atleast_1d(axes)

        db = to_db(frame)
        im = axes[0].imshow(db, cmap='gray', vmin=db_range[0], vmax=db_range[1],
                            aspect='equal', interpolation='nearest')
        axes[0].set_title(f'frame {frame_n} ({file_type})')
        axes[0].set_xlabel('x / A-line index')
        axes[0].set_ylabel('z index')
        fig.colorbar(im, ax=axes[0], label='dB')

        if brightfield_img is not None:
            axes[1].imshow(brightfield_img, interpolation='nearest')
            axes[1].set_title('brightfield preview')
            axes[1].axis('off')

    else:
        db = to_db(frame)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(db, cmap='gray', vmin=db_range[0], vmax=db_range[1],
                       aspect='equal', interpolation='nearest')
        ax.set_title(f'frame {frame_n} ({file_type})')
        ax.set_xlabel('x / A-line index')
        ax.set_ylabel('z index')
        fig.colorbar(im, ax=ax, label='dB')

    fig.tight_layout()
    plt.show()

# %% display
if brightfield:
    n_panels = 2 if brightfield_img is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    axes = np.atleast_1d(axes)

    db = to_db(frame)
    im = axes[0].imshow(db, cmap='gray', vmin=db_range[0], vmax=db_range[1],
                        aspect='equal', interpolation='nearest')
    axes[0].set_title(f'frame {frame_n} ({file_type})')
    axes[0].set_xlabel('x / A-line index')
    axes[0].set_ylabel('z index')
    fig.colorbar(im, ax=axes[0], label='dB')

    if brightfield_img is not None:
        axes[1].imshow(brightfield_img, interpolation='nearest')
        axes[1].set_title('brightfield preview')
        axes[1].axis('off')
else:
    db = to_db(frame)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(db, cmap='gray', vmin=db_range[0], vmax=db_range[1],
                   aspect='equal', interpolation='nearest')
    ax.set_title(f'frame {frame_n} ({file_type})')
    ax.set_xlabel('x / A-line index')
    ax.set_ylabel('z index')
    fig.colorbar(im, ax=ax, label='dB')

fig.tight_layout()
plt.show()
# %%
