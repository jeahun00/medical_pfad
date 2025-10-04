#!/usr/bin/env python3
"""
nii2images.py — Convert NIfTI (.nii/.nii.gz) volumes to image files (PNG/JPG) with optional
percentile-based intensity windowing, center-crop, resizing, and plane selection.

Requirements:
  pip install nibabel numpy pillow tqdm

Usage examples:
  # Basic: export all axial slices as 8-bit PNGs using 1–99 percentile windowing
  python nii2images.py /path/to/volume.nii.gz -o out_dir

  # Only every 2nd slice, coronal view, 16-bit PNG, fixed window, and center-crop 256x256
  python nii2images.py vol.nii.gz -o out --plane coronal --stride 2 --bit-depth 16 \
      --vmin 0 --vmax 4000 --center-crop 256 256

  # Resize to 256x256 while keeping aspect ratio via letterboxing (padding)
  python nii2images.py vol.nii.gz -o out --resize 256 256 --keep-aspect

  # Select a subset of slices [start, end] in the chosen plane (inclusive)
  python nii2images.py vol.nii.gz -o out --start 20 --end 120

Notes:
- By default, intensities are normalized using 1–99 percentiles to be robust across subjects.
- Orientation is canonicalized to RAS to avoid left-right flips across datasets.
- HCP structural volumes are 3D; this script also handles 4D by selecting --volume-index.

Filename templating:
- The output filename pattern supports the following fields:
    {index}   : zero-based slice index within the requested range
    {ext}     : output extension (png/jpg)
    {subject} : inferred subject ID (last numeric directory in input path) or provided by --subject-id
    {volume}  : input volume stem (e.g., T2w_acpc_dc_restore)
- Default pattern: "{subject}_{volume}_slice_{index:04d}.{ext}"
"""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
import re
import nibabel as nib


def letterbox_resize(img: np.ndarray, size, resample=Image.LANCZOS, fill_value=0):
    """Resize 2D numpy array to `size` (W,H) keeping aspect ratio with padding (letterbox)."""
    target_w, target_h = size
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    # Resize
    pil = Image.fromarray(img)
    pil = pil.resize((new_w, new_h), resample=resample)
    resized = np.array(pil)

    # Pad
    out = np.full((target_h, target_w), fill_value, dtype=resized.dtype)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    out[top:top+new_h, left:left+new_w] = resized
    return out


def center_crop(img: np.ndarray, crop_w: int, crop_h: int):
    h, w = img.shape[:2]
    x1 = max(0, (w - crop_w) // 2)
    y1 = max(0, (h - crop_h) // 2)
    x2 = min(w, x1 + crop_w)
    y2 = min(h, y1 + crop_h)
    return img[y1:y2, x1:x2]


def normalize_to_uint(img: np.ndarray, vmin=None, vmax=None, perc=None, bit_depth=8):
    """
    Normalize float image to uint8/uint16 using either fixed (vmin,vmax) or percentile (perc=(p1,p2)).
    """
    if perc is not None:
        p1, p2 = perc
        vmin = np.percentile(img, p1)
        vmax = np.percentile(img, p2)
    elif vmin is None or vmax is None:
        # Fallback: robust window
        vmin, vmax = np.percentile(img, 1), np.percentile(img, 99)

    img = np.clip(img, vmin, vmax)
    if bit_depth == 8:
        out = (255.0 * (img - vmin) / (vmax - vmin + 1e-12)).round().astype(np.uint8)
    elif bit_depth == 16:
        out = (65535.0 * (img - vmin) / (vmax - vmin + 1e-12)).round().astype(np.uint16)
    else:
        raise ValueError("bit_depth must be 8 or 16")
    return out


def extract_slices(arr3d: np.ndarray, plane: str):
    """
    Return a list of 2D slices from a 3D array in the desired plane.
    Assumes arr3d is in RAS orientation.
    Plane mapping (RAS):
      - axial:    iterate over k (arr3d[:, :, k])
      - coronal:  iterate over j (arr3d[:, j, :])
      - sagittal: iterate over i (arr3d[i, :, :])
    """
    plane = plane.lower()
    if plane == "axial":
        return [arr3d[:, :, k] for k in range(arr3d.shape[2])]
    elif plane == "coronal":
        return [arr3d[:, j, :] for j in range(arr3d.shape[1])]
    elif plane == "sagittal":
        return [arr3d[i, :, :] for i in range(arr3d.shape[0])]
    else:
        raise ValueError("plane must be one of: axial, coronal, sagittal")


def infer_subject_from_path(p: Path) -> str:
    """
    Infer subject ID as the last purely-numeric directory in the input path.
    Falls back to 'subject' if none found.
    """
    for part in reversed(p.parts[:-1]):  # exclude filename
        if re.fullmatch(r"\d+", part):
            return part
    return "subject"


def volume_stem_from_name(p: Path) -> str:
    """
    Extract volume stem from filename, robust to .nii.gz or .nii endings.
    """
    name = p.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return p.stem


def main():
    ap = argparse.ArgumentParser(description="Convert NIfTI volume to 2D image slices.")
    ap.add_argument("input", type=str, help="Path to .nii or .nii.gz")
    ap.add_argument("-o", "--output", type=str, required=True, help="Output directory")
    ap.add_argument("--plane", type=str, default="axial", choices=["axial", "coronal", "sagittal"],
                    help="Which plane to slice along (default: axial)")
    ap.add_argument("--start", type=int, default=None, help="Start slice index (inclusive)")
    ap.add_argument("--end", type=int, default=None, help="End slice index (inclusive)")
    ap.add_argument("--stride", type=int, default=1, help="Take every Nth slice (default: 1)")
    ap.add_argument("--bit-depth", type=int, default=8, choices=[8,16], help="8 or 16-bit output")
    ap.add_argument("--vmin", type=float, default=None, help="Fixed window min (overrides percentile)")
    ap.add_argument("--vmax", type=float, default=None, help="Fixed window max (overrides percentile)")
    ap.add_argument("--percentile", type=float, nargs=2, metavar=("P1","P2"),
                    default=(1.0, 99.0),
                    help="Percentile window (default: 1 99). Ignored if vmin/vmax set.")
    ap.add_argument("--center-crop", type=int, nargs=2, metavar=("W","H"), default=None,
                    help="Center-crop to WxH after windowing")
    ap.add_argument("--resize", type=int, nargs=2, metavar=("W","H"), default=None,
                    help="Resize to WxH after windowing/cropping")
    ap.add_argument("--keep-aspect", action="store_true",
                    help="When used with --resize, keep aspect via letterboxing (padding)")
    ap.add_argument("--output-ext", type=str, default="png", choices=["png","jpg","jpeg"],
                    help="Image format (default: png)")
    ap.add_argument("--output-pattern", type=str,
                    default="{subject}_{volume}_slice_{index:04d}.{ext}",
                    help=("Filename pattern; fields: {index}, {ext}, {subject}, {volume}. "
                          "Default: '{subject}_{volume}_slice_{index:04d}.{ext}'"))
    ap.add_argument("--volume-index", type=int, default=0,
                    help="For 4D input select this volume index (default: 0)")
    ap.add_argument("--invert", action="store_true",
                    help="Invert intensities after normalization (useful for some contrasts)")
    ap.add_argument("--subject-id", type=str, default=None,
                    help="Override inferred subject ID embedded in filenames")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve subject & volume names for templating
    subject_id = args.subject_id or infer_subject_from_path(in_path)
    volume_stem = volume_stem_from_name(in_path)

    # Load and canonicalize to RAS
    img = nib.load(str(in_path))
    # Reorient to canonical RAS to avoid flips and use get_fdata to apply scl_slope/intercept
    img_canon = nib.as_closest_canonical(img)
    data = img_canon.get_fdata(dtype=np.float32)

    # Handle 4D by selecting one volume
    if data.ndim == 4:
        if not (0 <= args.volume_index < data.shape[3]):
            raise IndexError(f"--volume-index out of range for 4D data with shape {data.shape}")
        data = data[..., args.volume_index]

    if data.ndim != 3:
        raise RuntimeError(f"Expected 3D or 4D volume; got shape {data.shape}")

    # Extract slices for requested plane
    slices = extract_slices(data, args.plane)

    # Slice range
    n = len(slices)
    s0 = args.start if args.start is not None else 0
    s1 = args.end if args.end is not None else (n - 1)
    s0 = max(0, s0)
    s1 = min(n - 1, s1)

    if s0 > s1:
        raise ValueError(f"Invalid slice range: start={args.start}, end={args.end}, total={n}")

    # Loop and save
    use_fixed = (args.vmin is not None) and (args.vmax is not None)
    fixed_vmin, fixed_vmax = args.vmin, args.vmax
    ptuple = None if use_fixed else tuple(args.percentile)

    idx = 0
    for k in tqdm(range(s0, s1 + 1, args.stride), desc="Saving slices"):
        sl = np.asarray(slices[k], dtype=np.float32)

        # Normalize to target bit-depth
        if use_fixed:
            sl_uint = normalize_to_uint(sl, vmin=fixed_vmin, vmax=fixed_vmax, perc=None, bit_depth=args.bit_depth)
        else:
            sl_uint = normalize_to_uint(sl, vmin=None, vmax=None, perc=ptuple, bit_depth=args.bit_depth)

        if args.invert:
            if args.bit_depth == 8:
                sl_uint = 255 - sl_uint
            else:
                sl_uint = 65535 - sl_uint

        # Optional center-crop
        if args.center_crop is not None:
            cw, ch = args.center_crop
            sl_uint = center_crop(sl_uint, cw, ch)

        # Optional resize
        if args.resize is not None:
            rw, rh = args.resize
            if args.keep_aspect:
                sl_uint = letterbox_resize(sl_uint, (rw, rh), fill_value=0)
            else:
                pil = Image.fromarray(sl_uint)
                sl_uint = np.array(pil.resize((rw, rh), resample=Image.LANCZOS))

        # Construct filename using templating context
        context = {
            "index": idx,
            "ext": args.output_ext,
            "subject": subject_id,
            "volume": volume_stem,
        }
        fname = args.output_pattern.format(**context)
        out_path = out_dir / fname

        # Save
        pil_mode = "I;16" if args.bit_depth == 16 and args.output_ext.lower() == "png" else None
        im = Image.fromarray(sl_uint)
        if pil_mode is not None:
            im = im.convert(pil_mode)
        im.save(str(out_path))
        idx += 1

    print(f"Done. Saved {idx} slices to {out_dir}")

if __name__ == "__main__":
    main()


"""
python dataset_preprocess/artifact_gen_hcp_tci_ver.py /code/code/datasets/HCP_1200_subject/100206/T1w/T2w_acpc_dc_restore.nii.gz \
    -o dataset_preprocess/artifact_gen_hcp --plane coronal --stride 2 \
    --bit-depth 16 --vmin 0 --vmax 4000 --center-crop 256 256

python dataset_preprocess/artifact_gen_hcp_tci_ver.py /code/code/datasets/HCP_1200_subject/100206/T1w/T2w_acpc_dc_restore_brain.nii.gz \
    -o dataset_preprocess/artifact_gen_hcp_tci_ver --plane coronal --stride 2 \
    --bit-depth 16 --vmin 0 --vmax 4000 --center-crop 256 256


"""