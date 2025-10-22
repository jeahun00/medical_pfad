#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch NIfTI (.nii/.nii.gz) -> NPY slice exporter with randomized subject split.

Features
- Random subject split (train/test) with fixed seed
- Configurable counts for train/test
- Select only a specific NIfTI path under each subject (e.g., T1w/T2w_acpc_dc_restore.nii.gz)
- Take center K slices (configurable)
- Per-slice min-max normalization to [0,1] (float32)
- Center-crop to (crop_size x crop_size)
- Save as .npy to separate train/test output dirs
- Write a single split file listing which subject is in train or test
"""

import os
import argparse
import random
import nibabel as nib
import numpy as np
from typing import List, Tuple


def list_subject_dirs(root_dir: str) -> List[str]:
    """Return a sorted list of subject directory names (digits-only)."""
    subs = []
    for name in os.listdir(root_dir):
        p = os.path.join(root_dir, name)
        if os.path.isdir(p) and name.isdigit():
            subs.append(name)
    subs.sort()
    return subs


def choose_split(subjects: List[str], train_count: int, test_count: int, seed: int) -> Tuple[List[str], List[str]]:
    """Randomly split subjects into train/test with given counts."""
    rng = random.Random(seed)
    pool = subjects[:]
    rng.shuffle(pool)

    if train_count + test_count > len(pool):
        raise ValueError(f"Requested train({train_count})+test({test_count}) > available subjects({len(pool)}).")

    train = pool[:train_count]
    test = pool[train_count:train_count + test_count]
    return train, test


def write_split_file(split_path: str, train: List[str], test: List[str]) -> None:
    """Write a single split file with lines like 'train 100206' or 'test 100307'."""
    os.makedirs(os.path.dirname(os.path.abspath(split_path)), exist_ok=True)
    with open(split_path, "w") as f:
        f.write("# split file: 'train <subject>' or 'test <subject>'\n")
        for s in train:
            f.write(f"train {s}\n")
        for s in test:
            f.write(f"test {s}\n")


def center_crop(img2d: np.ndarray, crop: int) -> np.ndarray:
    """Center-crop to (crop x crop). If smaller than crop, pad with zeros then crop."""
    h, w = img2d.shape
    if h < crop or w < crop:
        pad_y = max(0, (crop - h + 1) // 2)
        pad_x = max(0, (crop - w + 1) // 2)
        img2d = np.pad(img2d, ((pad_y, pad_y), (pad_x, pad_x)), mode='constant', constant_values=0)
        h, w = img2d.shape

    y0 = (h - crop) // 2
    x0 = (w - crop) // 2
    return img2d[y0:y0 + crop, x0:x0 + crop]


def pick_center_indices(depth: int, k: int) -> List[int]:
    """Return k indices centered around depth//2 (even/odd depth handled)."""
    if k <= 0:
        return []
    if k > depth:
        # If requested more than available, clamp to all
        return list(range(depth))
    center = depth // 2
    half = k // 2
    start = max(0, center - half)
    end = start + k
    if end > depth:
        end = depth
        start = end - k
    return list(range(start, end))


def save_slices_as_npy(nifti_path: str,
                       subject: str,
                       out_dir: str,
                       num_slices: int,
                       crop: int,
                       rotate90: bool) -> int:
    """
    Load NIfTI, select center num_slices slices (axis=2), normalize [0,1], center-crop, save .npy.
    Returns number of saved slices.
    """
    if not os.path.exists(nifti_path):
        print(f"[WARN] Missing file: {nifti_path}")
        return 0

    try:
        img = nib.load(nifti_path)
        vol = img.get_fdata()  # float64
    except Exception as e:
        print(f"[ERROR] Failed to load {nifti_path}: {e}")
        return 0

    if vol.ndim != 3:
        print(f"[WARN] Not 3D volume ({vol.ndim}D), skipping: {nifti_path}")
        return 0

    h, w, d = vol.shape
    if d == 0:
        print(f"[WARN] Empty depth, skipping: {nifti_path}")
        return 0

    indices = pick_center_indices(d, num_slices)
    os.makedirs(out_dir, exist_ok=True)

    saved = 0
    for idx in indices:
        sl = vol[:, :, idx]

        if rotate90:
            sl = np.rot90(sl)

        # per-slice min-max normalize to [0,1]
        vmin = float(np.min(sl))
        vmax = float(np.max(sl))
        if vmax <= vmin:
            # flat slice, skip
            continue
        sl = (sl - vmin) / (vmax - vmin)
        sl = sl.astype(np.float32)

        sl = center_crop(sl, crop)

        out_name = f"brain_{subject}_{idx:03d}.npy"  # use original slice index
        np.save(os.path.join(out_dir, out_name), sl)
        saved += 1

    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Batch convert specific NIfTI under each subject to center N slices as NPY with train/test split.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument("--root", "-r", type=str, required=True,
                        help="Root directory containing subject folders (e.g., .../HCP_1200_subject).")

    parser.add_argument("--rel-nifti", type=str, default="T1w/T2w_acpc_dc_restore.nii.gz",
                        help="Relative NIfTI path under each subject folder to read.\n"
                             "Example: 'T1w/T2w_acpc_dc_restore.nii.gz'")

    parser.add_argument("--train-count", type=int, default=250,
                        help="Number of subjects to sample for train.")
    parser.add_argument("--test-count", type=int, default=40,
                        help="Number of subjects to sample for test.")

    parser.add_argument("--train-out", type=str, required=True,
                        help="Output directory for train .npy slices.")
    parser.add_argument("--test-out", type=str, required=True,
                        help="Output directory for test .npy slices.")

    parser.add_argument("--split-file", type=str, default="subject_split.txt",
                        help="Path to write the split text file (single file with train/test lines).")

    parser.add_argument("--num-slices", type=int, default=20,
                        help="Number of center slices to export per volume.")
    parser.add_argument("--crop-size", type=int, default=256,
                        help="Center-crop size (crop x crop).")

    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for subject split reproducibility.")

    parser.add_argument("--no-rotate", action="store_true",
                        help="Disable np.rot90 for each slice (rotation is enabled by default).")

    args = parser.parse_args()

    # 1) List available subjects
    subjects = list_subject_dirs(args.root)
    if not subjects:
        raise SystemExit(f"No subject directories found under: {args.root}")

    # 2) Choose split
    train_subs, test_subs = choose_split(subjects, args.train_count, args.test_count, args.seed)

    # 3) Write split file (single)
    write_split_file(args.split_file, train_subs, test_subs)
    print(f"[INFO] Wrote split file: {args.split_file} (train {len(train_subs)}, test {len(test_subs)})")

    # 4) Process each split
    total_saved_train = 0
    for s in train_subs:
        nifti_path = os.path.join(args.root, s, args.rel_nifti)
        saved = save_slices_as_npy(
            nifti_path=nifti_path,
            subject=s,
            out_dir=args.train_out,
            num_slices=args.num_slices,
            crop=args.crop_size,
            rotate90=(not args.no_rotate),
        )
        print(f"[TRAIN] {s}: saved {saved} slices")
        total_saved_train += saved

    total_saved_test = 0
    for s in test_subs:
        nifti_path = os.path.join(args.root, s, args.rel_nifti)
        saved = save_slices_as_npy(
            nifti_path=nifti_path,
            subject=s,
            out_dir=args.test_out,
            num_slices=args.num_slices,
            crop=args.crop_size,
            rotate90=(not args.no_rotate),
        )
        print(f"[TEST ] {s}: saved {saved} slices")
        total_saved_test += saved

    print("\n========== Summary ==========")
    print(f"Subjects (train/test): {len(train_subs)} / {len(test_subs)}")
    print(f"Slices saved (train/test): {total_saved_train} / {total_saved_test}")
    print(f"Train out: {args.train_out}")
    print(f"Test  out: {args.test_out}")


if __name__ == "__main__":
    main()


"""

# test
python dataset_preprocess/batch_nii_to_npy.py \
  --root /code/code/datasets/HCP_1200_subject \
  --rel-nifti T1w/T2w_acpc_dc_restore.nii.gz \
  --train-count 250 --test-count 40 --seed 123 \
  --num-slices 20 --crop-size 256 \
  --train-out ./out/train --test-out ./out/test \
  --split-file ./out/subject_split.txt

"""