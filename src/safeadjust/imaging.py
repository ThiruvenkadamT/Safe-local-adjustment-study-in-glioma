"""Image preparation: slices for ResNet-18, 3D volumes for BrainIAC and hand-made image features."""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, zoom

SEQUENCES = ("t1c", "t2", "flair")
BACKGROUND = -5
VERSIONS = ("base", "crop96", "crop160", "tumor", "percentile")
FEATURE_NAMES = [
    f"{s}_{k}"
    for s in SEQUENCES
    for k in (
        "mean",
        "sd",
        "skew",
        "kurtosis",
        "p10",
        "p50",
        "p90",
        "entropy",
        "contrast",
        "homogeneity",
        "energy",
        "correlation",
        "core_minus_rim",
    )
] + [
    "log_volume",
    "elongation",
    "flatness",
    "surface",
    "enhancing",
    "mismatch_t2_minus_flair",
    "mismatch_share",
    "mismatch_flair_edge",
]


def load(path):
    return nib.as_closest_canonical(nib.load(path))


def to_array(image, dtype=np.float32):
    a = np.asarray(image.dataobj, dtype=dtype)
    return a[..., 0] if a.ndim == 4 else a


def tcga_mask(files):
    """Some corrected TCGA masks have a slightly different header. The geometry of the scan is used
    and the mask must lie inside the brain."""
    reference = nib.load(files["t1c"])
    brain = np.asarray(load(files["t1c"]).dataobj) != 0
    values = np.asarray(nib.load(files["mask"]).dataobj)
    with_scan_header = nib.Nifti1Image((values > 0.5).astype(np.uint8), reference.affine)
    options = [nib.as_closest_canonical(with_scan_header), load(files["mask"])]
    inside = []
    for option in options:
        mask = np.asarray(option.dataobj) > 0.5
        inside.append(brain[mask].mean() if option.shape == brain.shape and mask.any() else 0)
    best = 0 if inside[0] >= 0.95 else int(np.argmax(inside))
    if inside[best] < 0.9:
        raise ValueError(f"tumor mask does not fit the brain ({inside[best]:.2f})")
    return options[best]


def load_mask(site, files):
    image = tcga_mask(files) if site == "TCGA" else load(files["mask"])
    mask = to_array(image) > 0.5
    if mask.sum() <= 50 and "second_mask" in files:  # empty automatic mask: the corrected one is used
        image = load(files["second_mask"])
        mask = to_array(image) > 0.5
    if mask.sum() <= 50:
        raise ValueError("tumor mask is empty")
    return mask, [float(v) for v in image.header.get_zooms()[:3]]


def load_sequence(path, shape):
    v = to_array(load(path))
    if v.shape != shape:
        raise ValueError(f"scan shape {v.shape} does not match mask {shape}")
    if (v != 0).sum() <= 1000:
        raise ValueError("scan is empty")
    return v


def standardize(v):
    """z-score inside the brain, clipped at 5 standard deviations; background is -5."""
    brain = v[v != 0]
    return np.where(v != 0, np.clip((v - brain.mean()) / (brain.std() + 1e-6), -5, 5), BACKGROUND)


def scale_by_percentiles(v):
    low, high = np.percentile(v[v != 0], [1, 99])
    scaled = np.clip((v - low) / (high - low + 1e-6), 0, 1) * 4 - 2
    return np.where(v != 0, scaled, BACKGROUND).astype(np.float32)


def extent(mask, axis):
    """First and last index of a mask along one axis."""
    return np.where(mask.any(tuple(a for a in range(3) if a != axis)))[0][[0, -1]]


def location_and_size(v, mask, zooms):
    """Distance from the midline, front to back, height (all relative to the brain) and log volume."""
    position = []
    for axis in range(3):
        first, last = extent(v > BACKGROUND, axis)
        position.append((np.where(mask)[axis].mean() - first) / (last - first))
    return [abs(position[0] - 0.5), position[1], position[2], np.log(mask.sum() * np.prod(zooms))]


def slice_plan(mask, n_slices):
    """Axial slices through the tumor and the center of the region."""
    low, high = np.percentile(np.where(mask)[2], [10, 90])
    slices = np.round(np.linspace(low, high, n_slices)).astype(int)
    return slices, [int(round(a.mean())) for a in np.where(mask)[:2]]


def cut_slices(v, slices, center, zooms, width_mm, size):
    half = [int(round(width_mm / 2 / u)) for u in zooms[:2]]
    v = np.pad(v[:, :, slices], ((half[0],) * 2, (half[1],) * 2, (0, 0)), constant_values=BACKGROUND)
    c = v[center[0] : center[0] + 2 * half[0], center[1] : center[1] + 2 * half[1]]
    c = zoom(c, (size / c.shape[0], size / c.shape[1], 1), order=1)
    return c.transpose(2, 1, 0)[:, ::-1]  # slice, row, column


def prepare_slices(site, files, cfg):
    """Slices (slice, sequence, row, column) and ten simple features."""
    mask, zooms = load_mask(site, files)
    slices, center = slice_plan(mask, cfg["n_slices"])
    images, simple = [], []
    for s in SEQUENCES:
        v = standardize(load_sequence(files[s], mask.shape))
        if s == "t1c":
            simple += location_and_size(v, mask, zooms)
        simple += [v[mask].mean(), v[mask].std()]
        images.append(cut_slices(v, slices, center, zooms, cfg["crop_mm"], cfg["size"]))
    return dict(base=np.stack(images, 1).astype(np.float16), simple=np.array(simple, np.float32))


def prepare_volume(site, files, cfg):
    """Cube (sequence, x, y, z) around the tumor and ten simple features."""
    mask, zooms = load_mask(site, files)
    center = [int(round(a.mean())) for a in np.where(mask)]
    half = [int(round(cfg["crop_mm"] / 2 / u)) for u in zooms]
    images, simple = [], []
    for s in SEQUENCES:
        v = standardize(load_sequence(files[s], mask.shape))
        if s == "t1c":
            simple += location_and_size(v, mask, zooms)
        simple += [v[mask].mean(), v[mask].std()]
        v = np.pad(np.where(v == BACKGROUND, 0, v), [(h, h) for h in half])
        c = v[tuple(slice(m, m + 2 * h) for m, h in zip(center, half))]
        images.append(zoom(c, [cfg["size"] / n for n in c.shape], order=1))
    return dict(base=np.stack(images).astype(np.float16), simple=np.array(simple, np.float32))


def intensity_features(values):
    a = values.astype(np.float64)
    mean, sd = a.mean(), a.std() + 1e-6
    z = (a - mean) / sd
    h = np.histogram(a, 32, (-5, 5))[0] / len(a)
    h = h[h > 0]
    entropy = -(h * np.log2(h)).sum()
    return [mean, sd, (z**3).mean(), (z**4).mean() - 3, *np.percentile(a, [10, 50, 90]), entropy]


def texture_features(v, mask, slices, bins=20):
    """Gray-level co-occurrence inside the tumor: neighbors at distance 1 in four directions."""
    q = np.clip(((v + 5) / 10 * bins).astype(int), 0, bins - 1)
    g = np.zeros((bins, bins))
    for k in slices:
        a, m = q[:, :, k], mask[:, :, k]
        rows, columns = a.shape
        for dx, dy in ((0, 1), (1, 0), (1, 1), (1, -1)):
            first = slice(0, rows - dx), slice(max(0, -dy), columns - max(0, dy))
            second = slice(dx, None), slice(max(0, dy), columns - max(0, -dy))
            both = m[first] & m[second]
            np.add.at(g, (a[first][both], a[second][both]), 1)
    g = g + g.T
    g /= max(g.sum(), 1)
    i, j = np.indices(g.shape)
    mean = (i * g).sum()
    variance = ((i - mean) ** 2 * g).sum() + 1e-9
    correlation = ((i - mean) * (j - mean) * g).sum() / variance
    return [((i - j) ** 2 * g).sum(), (g / (1 + abs(i - j))).sum(), (g**2).sum(), correlation]


def shape_features(box_mask, t1c, mask, zooms):
    points = np.argwhere(box_mask) * np.array(zooms)
    axes = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(points.T)), 1e-6))[::-1]
    surface = (box_mask & ~binary_erosion(box_mask)).sum()
    return [
        np.log(mask.sum() * np.prod(zooms)),
        axes[1] / axes[0],
        axes[2] / axes[0],
        np.log(surface / box_mask.sum() ** (2 / 3)),
        (t1c[box_mask] > 2).mean(),
    ]


def prepare_variants(site, files, cfg):
    """All image versions of the image experiments, simple features and hand-made image features."""
    mask, zooms = load_mask(site, files)
    slices, center = slice_plan(mask, cfg["n_slices"])
    box = tuple(slice(max(0, a - 6), b + 7) for a, b in (extent(mask, axis) for axis in range(3)))
    box_mask = mask[box]
    core = binary_erosion(box_mask, iterations=3)
    core = core if core.sum() > 30 else box_mask
    rim = binary_dilation(box_mask, iterations=5) & ~box_mask
    images, simple, features, boxes = {k: [] for k in VERSIONS}, [], [], {}
    for s in SEQUENCES:
        raw = load_sequence(files[s], mask.shape)
        v, by_percentile = standardize(raw), scale_by_percentiles(raw)
        if s == "t1c":
            simple += location_and_size(v, mask, zooms)
        simple += [v[mask].mean(), v[mask].std()]
        q = boxes[s] = v[box]
        outside = rim & (q > BACKGROUND)
        contrast = q[core].mean() - (q[outside].mean() if outside.any() else 0)
        features += intensity_features(v[mask]) + texture_features(v, mask, slices) + [contrast]
        sources = dict(
            base=(v, 128),
            crop96=(v, 96),
            crop160=(v, 160),
            tumor=(np.where(mask, v, BACKGROUND), 128),
            percentile=(by_percentile, 128),
        )
        for name, (source, width) in sources.items():
            images[name].append(cut_slices(source, slices, center, zooms, width, cfg["size"]))
    # T2-FLAIR mismatch: bright on T2, dark on FLAIR inside, with a brighter FLAIR edge
    t2, flair = boxes["t2"], boxes["flair"]
    edge = box_mask & ~core if (box_mask & ~core).sum() > 10 else box_mask
    mismatch = [
        (t2[core] - flair[core]).mean(),
        ((t2[core] > 1) & (flair[core] < 0.5)).mean(),
        flair[edge].mean() - flair[core].mean(),
    ]
    features += shape_features(box_mask, boxes["t1c"], mask, zooms) + mismatch
    out = {k: np.stack(x, 1).astype(np.float16) for k, x in images.items()}
    return out | dict(simple=np.array(simple, np.float32), features=np.array(features, np.float32))


def prepare_all(table, files, prepare, cfg, cache):
    """Prepare every patient once and keep the arrays on disk. Returns the patients and their arrays."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    kept, arrays = [], []
    for i, row in enumerate(table.itertuples()):
        settings = f"{cfg['size']}_{cfg['crop_mm']}_{cfg.get('n_slices', 0)}"
        path = cache / f"{prepare.__name__}_{row.site}_{row.pid}_{settings}.npz"
        try:
            if not path.exists():
                np.savez(path, **prepare(row.site, files[(row.site, row.pid)], cfg))
            arrays.append(dict(np.load(path)))
            kept.append(row.Index)
        except (KeyError, ValueError, OSError) as error:
            print("left out", row.site, row.pid, type(error).__name__, error)
        if (i + 1) % 40 == 0:
            print(f"{i + 1}/{len(table)} patients prepared", flush=True)
    if not arrays:
        raise SystemExit("No scans were found. See data/README.md for the download steps.")
    stacked = {k: np.stack([a[k] for a in arrays]) for k in arrays[0]}
    return table.loc[kept].reset_index(drop=True), stacked
