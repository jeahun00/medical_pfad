#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Combined MRI artifact simulator: Aliasing (undersampling) + Gibbs (truncation)
# - Input: images in a folder (jpg/png/tif/...) treated as magnitude images per channel
# - Output: artifacted images saved to output folder with filename suffixes
# - Controls:
#     Fixed strengths: --R, --acs-lines, --axis
#     Random strengths: --random plus --R-min/--R-max and --cutoff-min/--cutoff-max
# - Aliasing: undersampling mask (1D along axis) with optional ACS region
# - Gibbs: hard low-pass rectangle keeping center fraction (cutoff-ratio of (H,W))
#
import os
import argparse
import glob
import numpy as np
import cv2
from typing import Tuple

# -----------------------------
# FFT helpers (centered)
# -----------------------------
def fft2c(img: np.ndarray) -> np.ndarray:
    """Centered 2D FFT for each channel independently."""
    if img.ndim == 2:
        return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))
    elif img.ndim == 3:
        out = np.zeros(img.shape, dtype=np.complex64)
        for c in range(img.shape[2]):
            out[..., c] = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img[..., c])))
        return out
    else:
        raise ValueError("fft2c expects 2D or 3D (H,W[,C]) array.")

def ifft2c(k: np.ndarray) -> np.ndarray:
    """Centered 2D IFFT for each channel independently."""
    if k.ndim == 2:
        return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k)))
    elif k.ndim == 3:
        out = np.zeros(k.shape, dtype=np.complex64)
        for c in range(k.shape[2]):
            out[..., c] = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k[..., c])))
        return out
    else:
        raise ValueError("ifft2c expects 2D or 3D (H,W[,C]) array.")

# -----------------------------
# Masks
# -----------------------------
def build_aliasing_mask_1d(shape: Tuple[int, int], axis: str, R: int, acs_lines: int) -> np.ndarray:
    """Build a 1D undersampling mask (bool) with ACS."""
    H, W = shape
    mask = np.zeros((H, W), dtype=bool)
    if axis not in ('y', 'x'):
        raise ValueError("axis must be 'y' or 'x'")
    if R <= 1:
        mask[:] = True
        return mask
    if axis == 'y':
        if acs_lines > 0:
            cy = H // 2
            s = max(0, cy - acs_lines // 2)
            e = min(H, cy + acs_lines // 2)
            mask[s:e, :] = True
        offset = (H // 2) % R
        for y in range(H):
            if not mask[y, 0] and ((y - offset) % R == 0):
                mask[y, :] = True
    else:  # axis == 'x'
        if acs_lines > 0:
            cx = W // 2
            s = max(0, cx - acs_lines // 2)
            e = min(W, cx + acs_lines // 2)
            mask[:, s:e] = True
        offset = (W // 2) % R
        for x in range(W):
            if not mask[0, x] and ((x - offset) % R == 0):
                mask[:, x] = True
    return mask

def build_gibbs_lowpass_mask(shape: Tuple[int, int], cutoff_ratio: float) -> np.ndarray:
    """Centered rectangular low-pass mask (bool), cutoff_ratio in (0,1]."""
    H, W = shape
    cutoff_ratio = max(1e-6, min(1.0, float(cutoff_ratio)))
    ky = int(round((H * cutoff_ratio) / 2.0))
    kx = int(round((W * cutoff_ratio) / 2.0))
    cy, cx = H // 2, W // 2
    mask = np.zeros((H, W), dtype=bool)
    y0, y1 = max(0, cy - ky), min(H, cy + ky)
    x0, x1 = max(0, cx - kx), min(W, cx + kx)
    mask[y0:y1, x0:x1] = True
    return mask

# -----------------------------
# Core apply
# -----------------------------
def apply_combo_artifacts(img: np.ndarray,
                          axis: str,
                          R: int,
                          acs_lines: int,
                          cutoff_ratio: float,
                          save_debug: bool = False,
                          debug_prefix: str = "") -> np.ndarray:
    """Apply aliasing (1D undersampling) and Gibbs (low-pass truncation) together."""
    img = img.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0

    k = fft2c(img)
    amask = build_aliasing_mask_1d(img.shape[:2], axis=axis, R=R, acs_lines=acs_lines)
    gmask = build_gibbs_lowpass_mask(img.shape[:2], cutoff_ratio=cutoff_ratio)
    combo = amask & gmask

    if save_debug and debug_prefix:
        cv2.imwrite(f"{debug_prefix}_alias_mask.png", (amask.astype(np.uint8) * 255))
        cv2.imwrite(f"{debug_prefix}_gibbs_mask.png", (gmask.astype(np.uint8) * 255))
        cv2.imwrite(f"{debug_prefix}_combo_mask.png", (combo.astype(np.uint8) * 255))

    if k.ndim == 2:
        k_art = np.where(combo, k, 0.0)
    else:
        k_art = np.zeros_like(k)
        for c in range(k.shape[2]):
            k_art[..., c] = np.where(combo, k[..., c], 0.0)

    img_rec = ifft2c(k_art)
    mag = np.abs(img_rec)
    mag = mag - mag.min()
    mag = mag / (mag.max() + 1e-8)
    mag = np.clip(mag, 0.0, 1.0)
    return mag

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
# Main / CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Simulate Aliasing + Gibbs artifacts together.")
    p.add_argument("-i", "--input", required=True, help="Input folder with images")
    p.add_argument("-o", "--output", required=True, help="Output folder")
    # axis에 'xy' 추가: 이미지마다 x/y 랜덤 선택 가능
    p.add_argument("--axis", default="y", choices=["y", "x", "xy"],
                   help="Undersampling axis (phase-encode). Use 'xy' to randomly choose per image.")
    p.add_argument("--R", type=int, default=2, help="Aliasing acceleration factor R (>=1; R=1 means no aliasing)")
    p.add_argument("--acs-lines", type=int, default=16, help="Number of ACS lines (center fully-sampled); can be 0")
    p.add_argument("--cutoff-ratio", type=float, default=0.7, help="Gibbs low-pass cutoff ratio in (0,1], 1=no truncation")
    # Randomization
    p.add_argument("--random", action="store_true", help="If set, randomize BOTH aliasing and Gibbs strengths")
    p.add_argument("--R-min", type=int, default=2, help="Min R (inclusive) when --random")
    p.add_argument("--R-max", type=int, default=4, help="Max R (inclusive) when --random")
    p.add_argument("--cutoff-min", type=float, default=0.5, help="Min cutoff ratio when --random")
    p.add_argument("--cutoff-max", type=float, default=0.9, help="Max cutoff ratio when --random")
    p.add_argument("--seed", type=int, default=0, help="Random seed (for reproducibility when --random)")
    # Debug / mask saving
    p.add_argument("--save-debug", action="store_true", help="Save masks for the first few images")
    p.add_argument("--debug-first-n", type=int, default=3, help="How many images to dump debug masks for")
    p.add_argument("--save-mask-all", action="store_true", help="Save masks for ALL images (overrides --debug-first-n)")
    p.add_argument("--dump-npy", action="store_true", help="Also save amask/gmask/combo as .npy boolean arrays")
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    files = list_images(args.input)
    if not files:
        raise SystemExit(f"No images found in {args.input}")

    for idx, path in enumerate(files):
        img = imread_any(path).astype(np.float32)

        # (1) R / cutoff 샘플링
        if args.random:
            R = int(rng.integers(low=max(1, args.R_min), high=max(args.R_max + 1, 2)))
            c_lo = max(1e-6, min(args.cutoff_min, args.cutoff_max))
            c_hi = max(args.cutoff_min, args.cutoff_max)
            cutoff = float(rng.uniform(low=c_lo, high=c_hi))
        else:
            R = max(1, int(args.R))
            cutoff = max(1e-6, min(1.0, float(args.cutoff_ratio)))

        # (2) axis 결정: x/y 고정 또는 xy면 랜덤 선택(이미지마다)
        if args.axis in ("x", "y"):
            axis_used = args.axis
        else:  # "xy"
            axis_used = "x" if rng.integers(0, 2) == 0 else "y"

        # (3) 마스크 저장 여부
        debug = args.save_debug and (idx < args.debug_first_n)
        if args.save_mask_all:
            debug = True

        base = os.path.splitext(os.path.basename(path))[0]
        dbg_prefix = os.path.join(args.output, f"{base}_axis{axis_used}_R{R}_c{cutoff:.2f}")

        out = apply_combo_artifacts(
            img=img,
            axis=axis_used,             # 랜덤/고정 축 적용
            R=R,
            acs_lines=max(0, int(args.acs_lines)),
            cutoff_ratio=cutoff,
            save_debug=debug,
            debug_prefix=dbg_prefix
        )

        # (4) 선택: .npy로 마스크 덤프
        if args.dump_npy:
            amask = build_aliasing_mask_1d(img.shape[:2], axis=axis_used, R=R, acs_lines=max(0, int(args.acs_lines)))
            gmask = build_gibbs_lowpass_mask(img.shape[:2], cutoff_ratio=cutoff)
            combo = amask & gmask
            np.save(dbg_prefix + "_alias_mask.npy", amask)
            np.save(dbg_prefix + "_gibbs_mask.npy", gmask)
            np.save(dbg_prefix + "_combo_mask.npy", combo)

        out_path = os.path.join(args.output, f"{base}_axis{axis_used}_aliasR{R}_gibbs{cutoff:.2f}.png")
        imwrite_any(out_path, out)

    print(f"Done. Processed {len(files)} images. Saved to: {args.output}")

if __name__ == "__main__":
    main()


"""

--R : Aliasing 강도 (크면 샘플링 간격↑ → FOV↓ → 접힘↑). 1이면 aliasing 없음. / 클수록 강함
--acs-lines : 중앙 ACS 유지 라인 수. 클수록 PI/복원 관점 안정성↑(여기선 단순 시뮬).
--axis : 언더샘플 축 (y=행/phase-encode commonly).
--cutoff-ratio : Gibbs 강도 (작을수록 고주파 더 많이 truncate → ringing↑). 1.0이면 Gibbs 없음. / 0 에 가까울수록 강함
--random : 켜면 R과 cutoff 둘 다 범위 내에서 샘플링.

# 1) 고정 세기
-> Gibbs 만 사용 / 강한강도로 적용 (Aliasing 없음)
python generate_artifact/gen_aliasing_plus_gibbs.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/gibbs_alias_artifact_fixed_g_only_high \
    --axis y --R 1 --acs-lines 24 --cutoff-ratio 0.2 \
    --save-mask-all
    
-> Gibbs 만 사용 / 중간강도로 적용 (Aliasing 없음)
python generate_artifact/gen_aliasing_plus_gibbs.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/gibbs_alias_artifact_fixed_g_only_mid \
    --axis y --R 1 --acs-lines 24 --cutoff-ratio 0.5 \
    --save-mask-all

-> Gibbs 만 사용 / 약한강도로 적용 (Aliasing 없음)
python generate_artifact/gen_aliasing_plus_gibbs.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/gibbs_alias_artifact_fixed_g_only_low \
    --axis y --R 1 --acs-lines 24 --cutoff-ratio 0.8 \
    --save-mask-all
    
-> Aliasing 만 사용 / 강하게 적용 (Gibbs 없음)
python generate_artifact/gen_aliasing_plus_gibbs.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/gibbs_alias_artifact_fixed_a_only_low \
    --axis y --R 1 --acs-lines 24 --cutoff-ratio 1.0 \
    --save-mask-all
    
-> Aliasing 만 사용 / 강하게 적용 (Gibbs 없음)
python generate_artifact/gen_aliasing_plus_gibbs.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/gibbs_alias_artifact_fixed_a_only_mid \
    --axis y --R 3 --acs-lines 24 --cutoff-ratio 1.0 \
    --save-mask-all
    
-> Aliasing 만 사용 / 강하게 적용 (Gibbs 없음)
python generate_artifact/gen_aliasing_plus_gibbs.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/gibbs_alias_artifact_fixed_a_only_high \
    --axis y --R 5 --acs-lines 24 --cutoff-ratio 1.0 \
    --save-mask-all


==========================================================================

# 2) 랜덤 세기: R∈[2,4], cutoff∈[0.5,0.9]
python generate_artifact/gen_aliasing_plus_gibbs.py \
    -i dataset_preprocess/convert_nii_png \
    -o generate_artifact/gibbs_alias_artifact_random_mixed \
    --axis xy --random --R-min 2 --R-max 4 --cutoff-min 0.5 --cutoff-max 0.9 --seed 0 \
    --save-mask-all


"""