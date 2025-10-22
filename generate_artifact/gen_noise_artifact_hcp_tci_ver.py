#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Gaussian White Noise simulator (mono or rgb)
# - Input: images in a folder (jpg/png/tif/...) treated as magnitude images per channel
# - Output: noised images saved to output folder with filename suffixes
# - Controls:
#     Fixed strength: --noise-std
#     Random strength: --random plus --std-min/--std-max
#     Noise mode: --mode {mono,rgb}  (mono = one 2D white noise shared across channels)
#
import os
import argparse
import glob
import numpy as np
import cv2

# -----------------------------
# IO utils
# -----------------------------
def imread_any(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return img

def imwrite_any(path: str, img: np.ndarray) -> None:
    out = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    if out.ndim == 3 and out.shape[2] == 3:
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, out)

def list_images(indir: str):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp", "*.webp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(indir, e)))
    files.sort()
    return files

# -----------------------------
# Core: Gaussian WHITE noise
# -----------------------------
def apply_gaussian_white_noise(img: np.ndarray,
                               noise_std: float,
                               mode: str,
                               rng: np.random.Generator,
                               save_debug: bool = False,
                               debug_prefix: str = "") -> np.ndarray:
    """
    Add white (i.i.d.) Gaussian noise with std=noise_std on [0,1] scale.

    mode='mono' : 하나의 2D 노이즈 맵을 만들어 모든 채널에 동일 적용 (luminance white noise).
    mode='rgb'  : 채널별로 독립 i.i.d. white noise 적용.
    """
    x = img.astype(np.float32)
    if x.max() > 1.0:
        x = x / 255.0

    H, W = x.shape[:2]

    if mode == "mono":
        # 하나의 2D white noise 생성 후 채널에 broadcast
        n2d = rng.normal(loc=0.0, scale=noise_std, size=(H, W)).astype(np.float32)
        if x.ndim == 2:
            noise = n2d
        else:
            noise = np.repeat(n2d[..., None], x.shape[2], axis=2)
    else:  # mode == "rgb"
        noise = rng.normal(loc=0.0, scale=noise_std, size=x.shape).astype(np.float32)

    y = x + noise
    y = np.clip(y, 0.0, 1.0)

    if save_debug and debug_prefix:
        # 노이즈 시각화(0~1)
        n_vis = noise if noise.ndim == 2 else noise[..., 0]
        n_vis = n_vis - n_vis.min()
        denom = (n_vis.max() + 1e-8)
        if denom > 0:
            n_vis = n_vis / denom
        imwrite_any(f"{debug_prefix}_noise_vis.png", n_vis)

        with open(f"{debug_prefix}_stats.txt", "w") as f:
            f.write(f"mode={mode}\n")
            f.write(f"noise_std={noise_std:.6f}\n")
            f.write(f"img_min={x.min():.6f}, img_max={x.max():.6f}, img_mean={x.mean():.6f}\n")
            f.write(f"noise_min={noise.min():.6f}, noise_max={noise.max():.6f}, noise_mean={noise.mean():.6f}\n")
            f.write(f"out_min={y.min():.6f}, out_max={y.max():.6f}, out_mean={y.mean():.6f}\n")

    return y, noise

# -----------------------------
# Main / CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Simulate Gaussian WHITE noise (mono or rgb) on images.")
    p.add_argument("-i", "--input", required=True, help="Input folder with images")
    p.add_argument("-o", "--output", required=True, help="Output folder")

    # Noise controls
    p.add_argument("--noise-std", type=float, default=0.02,
                   help="Gaussian noise std on [0,1] scale (ignored if --random).")
    p.add_argument("--random", action="store_true",
                   help="If set, sample noise std uniformly in [--std-min, --std-max] per image.")
    p.add_argument("--std-min", type=float, default=0.005, help="Min std when --random")
    p.add_argument("--std-max", type=float, default=0.05, help="Max std when --random")

    # Noise mode: mono(기본) or rgb
    p.add_argument("--mode", choices=["mono", "rgb"], default="mono",
                   help="mono: one 2D white noise shared across channels; rgb: per-channel i.i.d. white noise")

    # Reproducibility
    p.add_argument("--seed", type=int, default=0, help="Random seed (for reproducibility)")

    # Debug / saving
    p.add_argument("--save-debug", action="store_true", help="Save debug artifacts for the first few images")
    p.add_argument("--debug-first-n", type=int, default=3, help="How many images to dump debug artifacts for")
    p.add_argument("--save-noise-all", action="store_true",
                   help="Save noise arrays for ALL images (overrides --debug-first-n)")
    p.add_argument("--dump-npy", action="store_true",
                   help="Also save noise array as .npy if debug is enabled")
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    files = list_images(args.input)
    if not files:
        raise SystemExit(f"No images found in {args.input}")

    # sanity for random ranges
    std_min = max(0.0, min(args.std_min, args.std_max))
    std_max = max(args.std_min, args.std_max)

    for idx, path in enumerate(files):
        img = imread_any(path).astype(np.float32)

        # sample std if random; else fixed
        if args.random:
            noise_std = float(rng.uniform(low=std_min, high=std_max))
        else:
            noise_std = max(0.0, float(args.noise_std))

        debug = args.save_debug and (idx < args.debug_first_n)
        if args.save_noise_all:
            debug = True

        base = os.path.splitext(os.path.basename(path))[0]
        dbg_prefix = os.path.join(args.output, f"{base}_mode{args.mode}_ns{noise_std:.4f}")

        # 이미지별로 독립 재현성 확보를 위해 시드 분기
        local_rng = np.random.default_rng(args.seed + idx)

        out, noise = apply_gaussian_white_noise(
            img=img,
            noise_std=noise_std,
            mode=args.mode,
            rng=local_rng,
            save_debug=debug,
            debug_prefix=dbg_prefix
        )

        if debug and args.dump_npy:
            np.save(dbg_prefix + "_noise.npy", noise.astype(np.float32))

        out_path = os.path.join(args.output, f"{base}_gauss_{args.mode}_ns{noise_std:.4f}.png")
        imwrite_any(out_path, out)

    print(f"Done. Processed {len(files)} images. Saved to: {args.output}")

if __name__ == "__main__":
    main()

"""
* 고정 표준편차 σ로 노이즈 추가:
python generate_artifact/gen_noise_artifact_hcp_tci_ver.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/noise_artifact_hcp \
    --noise-std 0.03

* 이미지별 랜덤 σ ~ U(std-min,std-max)σ ∼ U(std-min,std-max):
python generate_artifact/gen_noise_artifact_hcp_tci_ver.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/noise_artifact_hcp \
    --random --std-min 0.01 --std-max 0.06 --seed 42

* 디버그(처음 3장에 대해 노이즈 시각화/통계 저장):
python generate_artifact/gen_noise_artifact_hcp_tci_ver.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/noise_artifact_hcp \
    --noise-std 0.02 --save-debug

"""
