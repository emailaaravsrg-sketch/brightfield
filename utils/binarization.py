import numpy as np
import scipy.ndimage as ndi
from cv2 import threshold, THRESH_OTSU, THRESH_BINARY
from skimage.filters import gaussian, sobel
from skimage.morphology import (
    disk,
    binary_closing,
    remove_small_objects,
    remove_small_holes,
)
from utils import groupAvg


def invert_frame(arr):
    ones_arr = np.ones(shape=arr.shape)
    return ones_arr - arr


def _correct_illumination(frame: np.ndarray, sigma_frac: float = 1/8):
    sigma = max(frame.shape) * sigma_frac
    bg = gaussian(frame, sigma=sigma, preserve_range=True)
    bg = np.maximum(bg, 1e-6)
    corrected = frame / bg
    corrected -= corrected.min()
    cmax = corrected.max()
    if cmax > 0:
        corrected /= cmax
    return corrected


def _binarize_brightfield(frame: np.ndarray, offset_threshold: float, min_size: int = 1):
    frame = frame.astype(np.float64)
    frame = _correct_illumination(frame)

    min_dim = min(frame.shape)
    bg_sigma = max(5.0, min_dim / 40.0)

    local_bg = gaussian(frame, sigma=bg_sigma, preserve_range=True)
    diff = frame - local_bg

    edge_map = sobel(frame)

    diff_std = np.std(diff)
    edge_std = np.std(edge_map)

    dark_mask = diff < (-0.30 * diff_std)
    strong_edges = edge_map > (0.70 * edge_std)

    boundary_seed = dark_mask | strong_edges
    boundary_seed = remove_small_objects(boundary_seed, 4)
    boundary_seed = binary_closing(boundary_seed, disk(1))

    padded = np.pad(boundary_seed, 1, mode="edge")
    filled = ndi.binary_fill_holes(padded)[1:-1, 1:-1]
    filled = ndi.binary_fill_holes(
        binary_closing(filled, disk(1))
    )

    particles = filled & (diff < (-0.10 * diff_std))
    particles = ndi.binary_fill_holes(particles)

    dynamic_min_size = max(min_size, int(round(min_dim / 30.0)))
    particles = remove_small_holes(
        particles,
        area_threshold=dynamic_min_size * 6,
        connectivity=1,
    )
    particles = remove_small_objects(
        particles,
        dynamic_min_size,
        connectivity=1,
    )

    labels, num = ndi.label(
        particles,
        structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    )

    max_allowed = 0.30 * particles.size

    for i in range(1, num + 1):
        if np.sum(labels == i) > max_allowed:
            particles[labels == i] = False

    return np.where(particles, 0, 1).astype(np.uint8)


def binarize(frame: np.ndarray, offset_threshold: float, binning_factor: int, min_size: int = 1, is_brightfield: bool = False):
    frame = frame.astype(np.float32)
    frame -= frame.min()
    if frame.max() > 0:
        frame /= frame.max()

    if is_brightfield:
        return _binarize_brightfield(frame, offset_threshold, min_size=min_size)

    if binning_factor > 1:
        frame = groupAvg(frame, binning_factor)

    blurred = gaussian(frame, sigma=1)
    frame_ubyte = (blurred * 255).astype(np.uint8)

    otsu_thresh, _ = threshold(frame_ubyte, 0, 255, THRESH_OTSU)
    final_thresh = max(0, min(255, otsu_thresh + offset_threshold))
    _, binary = threshold(frame_ubyte, final_thresh, 255, THRESH_BINARY)

    binary_bool = binary > 0

    if min_size > 1:
        binary_bool = remove_small_objects(binary_bool, min_size)

    return binary_bool.astype(np.uint8)

def sia_radial_average(frame: np.ndarray):
    nx, ny = frame.shape
    mask = np.ones_like(frame)
    dists = np.sqrt(np.arange(-1*nx/2, nx/2)[:,None]**2 + np.arange(-1*ny/2, ny/2)[None,:]**2)
    bins = np.arange(max(nx,ny)/2+1)
    histo_of_bins = np.histogram(dists[mask==1], bins)[0]
    h = np.histogram(dists[mask==1], bins, weights=frame[mask==1])[0]
    return h/histo_of_bins
