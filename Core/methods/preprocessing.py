import numpy as np
import matplotlib.pyplot as plt
import cv2
from Core.methods.demosaic import *
from Core.methods.white_balance import *
from Core.methods.ccm import *
from Core.methods.exposure import *
from Core.methods.gamma import *

# ---------------------------------------------------
# SMART DEAD PIXEL CORRECTION
# ---------------------------------------------------
def dead_pixel_correction_locked(raw_img, pattern=None):

    meanv = float(raw_img.mean())
    maxv  = float(raw_img.max())

    # adaptive defaults
    ratio = 5.0
    dark_ratio = 0.15
    sat_ignore = 0.98

    if maxv > 1.10:
        ratio = 8.0
        dark_ratio = 0.08
        sat_ignore = 0.92

    elif meanv < 0.10:
        ratio = 4.5
        dark_ratio = 0.18
        sat_ignore = 0.99

    h, w = raw_img.shape

    out = raw_img.copy()
    mask = np.zeros((h, w), dtype=bool)

    for r in range(2):
        for c in range(2):

            yy = np.arange(2 + r, h - 2, 2)
            xx = np.arange(2 + c, w - 2, 2)

            if len(yy) == 0 or len(xx) == 0:
                continue

            Y, X = np.meshgrid(yy, xx, indexing="ij")

            center = raw_img[Y, X]

            n1 = raw_img[Y-2, X]
            n2 = raw_img[Y+2, X]
            n3 = raw_img[Y, X-2]
            n4 = raw_img[Y, X+2]

            neigh = np.stack([n1,n2,n3,n4], axis=0)

            med = np.median(neigh, axis=0)

            valid = (center < sat_ignore) & (med < sat_ignore)

            hot  = valid & (center > med * ratio + 1e-6)
            dead = valid & (med > 0.01) & (center < med * dark_ratio)

            bad = hot | dead

            out[Y[bad], X[bad]] = med[bad]
            mask[Y[bad], X[bad]] = True

    meta = {
        "ratio": ratio,
        "dark_ratio": dark_ratio,
        "sat_ignore": sat_ignore
    }

    return out.astype(np.float32), mask, meta


# ---------------------------------------------------
# RUN DPC ON BATCH
# ---------------------------------------------------
def run_dpc_batch(raw_sets, show=True, debug=False):

    dpc_sets = []
    dpc_masks = []

    n = len(raw_sets)

    if show:
        fig, ax = plt.subplots(n, 3, figsize=(15,5*n))

        if n == 1:
            ax = np.array(ax).reshape(1,3)

    for i, d in enumerate(raw_sets):

        raw0 = d["linear"]

        out, mask, meta = dead_pixel_correction_locked(
            raw0,
            d["pattern"]
        )

        dpc_sets.append(out)
        dpc_masks.append(mask)

        if show:

            show0 = np.clip(raw0/(raw0.max()+1e-8),0,1)
            show1 = np.clip(out /(out.max()+1e-8),0,1)
            show2 = mask.astype(np.float32)

            ax[i,0].imshow(show0, cmap="gray")
            ax[i,0].set_title(f"IMG {i+1} Input")
            ax[i,0].axis("off")

            ax[i,1].imshow(show1, cmap="gray")
            ax[i,1].set_title(f"IMG {i+1} After DPC")
            ax[i,1].axis("off")

            ax[i,2].imshow(show2, cmap="gray")
            ax[i,2].set_title(f"IMG {i+1} Corrected")
            ax[i,2].axis("off")

        if debug:

            changed = int(mask.sum())
            pct = 100 * changed / mask.size

            print(f"\nIMG {i+1}")
            print("ratio/dark/sat :",
                  meta["ratio"],
                  meta["dark_ratio"],
                  meta["sat_ignore"])
            print("Corrected Pixels:", changed)
            print("Corrected %:", round(pct,6))

            if pct < 0.05:
                print("VERDICT: ✅ Excellent.")
            elif pct < 0.15:
                print("VERDICT: ✅ Safe.")
            elif pct < 0.30:
                print("VERDICT: ⚠ Acceptable.")
            else:
                print("VERDICT: ❌ Too aggressive.")

    if show:
        plt.tight_layout()
        plt.show()

    return dpc_sets, dpc_masks


# ---------------------------------------------------
# PHONE CALIBRATED LENS SHADING CORRECTION
# ---------------------------------------------------
def lens_shading_correction_best(
    raw_img,
    gain_path="Core/data/calibration/lsc/phone_lsc_gain.npy",
    strength=0.92,
    smooth_sigma=10
):

    h, w = raw_img.shape

    # load saved gain map
    gain = np.load(gain_path).astype(np.float32)

    # resize if shape mismatch
    if gain.shape != raw_img.shape:
        gain = cv2.resize(
            gain,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        )

    # optional smoothing
    if smooth_sigma > 0:
        gain = cv2.GaussianBlur(
            gain,
            (0,0),
            smooth_sigma
        )

    # strength blending
    gain = 1.0 + strength * (gain - 1.0)

    # normalize center
    gain /= gain[h//2, w//2]

    # apply
    out = raw_img * gain

    return out.astype(np.float32), gain.astype(np.float32)

def lens_shading_correction_true(raw_img, strength=0.22, power=2.0):

    h, w = raw_img.shape

    y, x = np.indices((h, w), dtype=np.float32)

    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0

    rx = (x - cx) / max(cx, 1)
    ry = (y - cy) / max(cy, 1)

    r = np.sqrt(rx**2 + ry**2)
    r = np.clip(r, 0, 1)

    # radial gain
    gain = 1.0 + strength * (r ** power)

    out = raw_img * gain

    return out.astype(np.float32), gain

# ---------------------------------------------------
# RUN LSC ON BATCH
# ---------------------------------------------------
def run_lsc_batch(
    dpc_sets,
    mode="phone",   # 🔥 ADD THIS
    gain_path="Core/data/calibration/lsc/phone_lsc_gain.npy",
    strength=0.92,
    smooth_sigma=10,
    show=True,
    debug=False
):

    lsc_sets = []
    gain_sets = []

    n = len(dpc_sets)

    if show:
        fig, ax = plt.subplots(n, 3, figsize=(15,5*n))

        if n == 1:
            ax = np.array(ax).reshape(1,3)

    for i, raw0 in enumerate(dpc_sets):

        if mode == "phone":
            out, gain = lens_shading_correction_best(
                raw0,
                gain_path=gain_path,
                strength=strength,
                smooth_sigma=smooth_sigma
            )

        elif mode == "dslr":
            out, gain = lens_shading_correction_true(
                raw0,
                strength=0.22,
                power=2.0
            )

        lsc_sets.append(out)
        gain_sets.append(gain)

        if show:

            show0 = np.clip(raw0 / (raw0.max()+1e-8), 0, 1)
            show1 = np.clip(out  / (out.max()+1e-8), 0, 1)
            show2 = (gain - gain.min()) / (
                gain.max() - gain.min() + 1e-8
            )

            ax[i,0].imshow(show0, cmap="gray")
            ax[i,0].set_title(f"IMG {i+1} Input")
            ax[i,0].axis("off")

            ax[i,1].imshow(show1, cmap="gray")
            ax[i,1].set_title(f"IMG {i+1} Phone LSC")
            ax[i,1].axis("off")

            ax[i,2].imshow(show2, cmap="gray")
            ax[i,2].set_title(f"IMG {i+1} Gain Map")
            ax[i,2].axis("off")

        if debug:

            h, w = gain.shape

            center = gain[h//2, w//2]
            corner = gain[0,0]

            print(f"\nIMG {i+1}")
            print("Center Gain :", float(center))
            print("Corner Gain :", float(corner))
            print("Input Max   :", float(raw0.max()))
            print("Output Max  :", float(out.max()))

    if show:
        plt.tight_layout()
        plt.show()

    return lsc_sets, gain_sets


# ---------------------------------------------------
# DEMOSAIC BATCH RUNNER
# ---------------------------------------------------
def run_demosaic_batch(
    prep_sets,
    raw_sets,
    method=demosaic_true_mhc_v2,
    method_name="MHC",
    show=True,
    debug=False
):

    demo_sets = []

    n = len(prep_sets)

    if show:
        fig, ax = plt.subplots(1, n, figsize=(6*n,6))

        if n == 1:
            ax = [ax]

    for i in range(n):

        raw_in = prep_sets[i]
        pattern = raw_sets[i]["pattern"]

        rgb = method(raw_in, pattern)

        rgb = rgb.astype(np.float32)

        demo_sets.append(rgb)

        # -----------------------------------
        # DISPLAY
        # -----------------------------------
        if show:

            show_img = np.clip(
                rgb / (rgb.max() + 1e-8),
                0,
                1
            )

            ax[i].imshow(show_img)
            ax[i].set_title(
                f"IMG {i+1}\n{method_name}"
            )
            ax[i].axis("off")

        # -----------------------------------
        # DEBUG
        # -----------------------------------
        if debug:

            ch_min  = rgb.min(axis=(0,1))
            ch_mean = rgb.mean(axis=(0,1))
            ch_max  = rgb.max(axis=(0,1))

            print(f"\nIMG {i+1}")
            print("Shape      :", rgb.shape)
            print("Min RGB    :", ch_min)
            print("Mean RGB   :", ch_mean)
            print("Max RGB    :", ch_max)

            if np.isnan(rgb).any():
                print("VERDICT: ❌ NaN values")
            elif np.isinf(rgb).any():
                print("VERDICT: ❌ Inf values")
            else:
                print("VERDICT: ✅ Safe for WB")

            if rgb.max() > 1.5:
                print("NOTE: ⚠ Highlight headroom kept")
            else:
                print("NOTE: ✅ Normal range")

    if show:
        plt.tight_layout()
        plt.show()

    return demo_sets

# ---------------------------------------------------
# WHITE BALANCE BATCH RUNNER
# ---------------------------------------------------
def run_wb_batch(
    demo_sets,
    raw_sets,
    method=wb_gray_world_true,
    method_name="Gray World",
    show=True,
    debug=False
):

    wb_sets = []

    n = len(demo_sets)

    if show:
        fig, ax = plt.subplots(1, n, figsize=(6*n,6))

        if n == 1:
            ax = [ax]

    for i in range(n):

        img = demo_sets[i].copy()

        # metadata gains available if needed
        gains = raw_sets[i]["wb"]

        # -----------------------------------
        # AUTO HANDLE CAMERA WB
        # -----------------------------------
        if method.__name__ == "wb_camera_true":
            out = method(img, gains)
        else:
            out = method(img)

        out = out.astype(np.float32)

        wb_sets.append(out)

        # -----------------------------------
        # DISPLAY
        # -----------------------------------
        if show:

            show_img = out.copy()
            show_img = np.maximum(show_img, 0)
            show_img = show_img / (show_img.max() + 1e-8)
            show_img = np.clip(show_img, 0, 1)

            ax[i].imshow(show_img)
            ax[i].set_title(
                f"IMG {i+1}\n{method_name}"
            )
            ax[i].axis("off")

        # -----------------------------------
        # DEBUG
        # -----------------------------------
        if debug:

            ch_min  = out.min(axis=(0,1))
            ch_mean = out.mean(axis=(0,1))
            ch_max  = out.max(axis=(0,1))

            print(f"\nIMG {i+1}")
            print("WB metadata :", gains)
            print("Min RGB     :", ch_min)
            print("Mean RGB    :", ch_mean)
            print("Max RGB     :", ch_max)

            if np.isnan(out).any():
                print("VERDICT: ❌ NaN values")
            elif np.isinf(out).any():
                print("VERDICT: ❌ Inf values")
            else:
                print("VERDICT: ✅ Safe for CCM")

            if out.max() > 3.0:
                print("NOTE: ⚠ Strong highlight growth")
            else:
                print("NOTE: ✅ Normal WB range")

    if show:
        plt.tight_layout()
        plt.show()

    return wb_sets

# ---------------------------------------------------
# CCM BATCH RUNNER
# ---------------------------------------------------
def run_ccm_batch(
    wb_sets,
    method=ccm_white_true_v2,
    method_name="CCM",
    show=True,
    debug=False
):

    ccm_sets = []

    n = len(wb_sets)

    if show:
        fig, ax = plt.subplots(1, n, figsize=(6*n,6))

        if n == 1:
            ax = [ax]

    for i in range(n):

        img = wb_sets[i].copy()

        out = method(img).astype(np.float32)

        ccm_sets.append(out)

        # -----------------------------------
        # DISPLAY
        # -----------------------------------
        if show:

            show_img = out.copy()
            show_img = np.maximum(show_img, 0)
            show_img = show_img / (show_img.max() + 1e-8)
            show_img = np.clip(show_img, 0, 1)

            ax[i].imshow(show_img)
            ax[i].set_title(
                f"IMG {i+1}\n{method_name}"
            )
            ax[i].axis("off")

        # -----------------------------------
        # DEBUG
        # -----------------------------------
        if debug:

            ch_min  = out.min(axis=(0,1))
            ch_mean = out.mean(axis=(0,1))
            ch_max  = out.max(axis=(0,1))

            print(f"\nIMG {i+1}")
            print("Min RGB  :", ch_min)
            print("Mean RGB :", ch_mean)
            print("Max RGB  :", ch_max)

            if np.isnan(out).any():
                print("VERDICT: ❌ NaN values")
            elif np.isinf(out).any():
                print("VERDICT: ❌ Inf values")
            else:
                print("VERDICT: ✅ Safe for Exposure")

            if out.max() > 3.0:
                print("NOTE: ⚠ Strong highlights preserved")
            else:
                print("NOTE: ✅ Normal CCM range")

    if show:
        plt.tight_layout()
        plt.show()

    return ccm_sets

# ---------------------------------------------------
# EXPOSURE BATCH RUNNER
# ---------------------------------------------------
def run_exposure_batch(
    ccm_sets,
    method=exp_identity_true,
    method_name="Exposure",
    show=True,
    debug=False,
    **kwargs
):

    exp_sets = []

    n = len(ccm_sets)

    if show:
        fig, ax = plt.subplots(1, n, figsize=(6*n,6))

        if n == 1:
            ax = [ax]

    for i in range(n):

        img = ccm_sets[i].copy()

        out = method(img, **kwargs).astype(np.float32)

        exp_sets.append(out)

        # -----------------------------------
        # DISPLAY
        # -----------------------------------
        if show:

            # if you already have exp_display_true use it
            try:
                show_img = exp_display_true(out)
            except:
                show_img = out.copy()
                show_img = np.maximum(show_img, 0)
                show_img = show_img / (show_img.max() + 1e-8)
                show_img = np.clip(show_img, 0, 1)

            ax[i].imshow(show_img)
            ax[i].set_title(
                f"IMG {i+1}\n{method_name}"
            )
            ax[i].axis("off")

        # -----------------------------------
        # DEBUG
        # -----------------------------------
        if debug:

            ch_min  = out.min(axis=(0,1))
            ch_mean = out.mean(axis=(0,1))
            ch_max  = out.max(axis=(0,1))

            print(f"\nIMG {i+1}")
            print("Min RGB  :", ch_min)
            print("Mean RGB :", ch_mean)
            print("Max RGB  :", ch_max)

            if np.isnan(out).any():
                print("VERDICT: ❌ NaN values")
            elif np.isinf(out).any():
                print("VERDICT: ❌ Inf values")
            else:
                print("VERDICT: ✅ Safe for Gamma")

            if out.max() > 3.0:
                print("NOTE: ⚠ Strong highlights preserved")
            else:
                print("NOTE: ✅ Normal exposure range")

    if show:
        plt.tight_layout()
        plt.show()

    return exp_sets

# ---------------------------------------------------
# GAMMA BATCH RUNNER
# ---------------------------------------------------
def run_gamma_batch(
    exp_sets,
    method=gamma_srgb_true,
    method_name="sRGB",
    show=True,
    debug=False,
    **kwargs
):

    gamma_sets = []

    n = len(exp_sets)

    if show:
        fig, ax = plt.subplots(1, n, figsize=(6*n,6))

        if n == 1:
            ax = [ax]

    for i in range(n):

        img = exp_sets[i].copy()

        out = method(img, **kwargs).astype(np.float32)

        gamma_sets.append(out)

        # -----------------------------------
        # DISPLAY
        # -----------------------------------
        if show:

            try:
                show_img = gamma_display_true(out)
            except:
                show_img = out.copy()
                show_img = np.maximum(show_img, 0)
                show_img = show_img / (show_img.max() + 1e-8)
                show_img = np.clip(show_img, 0, 1)

            ax[i].imshow(show_img)
            ax[i].set_title(
                f"IMG {i+1}\n{method_name}"
            )
            ax[i].axis("off")

        # -----------------------------------
        # DEBUG
        # -----------------------------------
        if debug:

            ch_min  = out.min(axis=(0,1))
            ch_mean = out.mean(axis=(0,1))
            ch_max  = out.max(axis=(0,1))

            print(f"\nIMG {i+1}")
            print("Min RGB  :", ch_min)
            print("Mean RGB :", ch_mean)
            print("Max RGB  :", ch_max)

            if np.isnan(out).any():
                print("VERDICT: ❌ NaN values")
            elif np.isinf(out).any():
                print("VERDICT: ❌ Inf values")
            else:
                print("VERDICT: ✅ Safe for Final Render")

            if out.max() > 1.6:
                print("NOTE: ⚠ HDR values still preserved")
            else:
                print("NOTE: ✅ Near display range")

    if show:
        plt.tight_layout()
        plt.show()

    return gamma_sets

# ---------------------------------------------------
# FINAL RENDER BATCH RUNNER
# ---------------------------------------------------
def run_final_render_batch(
    gamma_sets,
    mode="phone",        # "phone" or "dslr"
    rotate_k=-1,
    vivid=1.0,
    show=True,
    debug=False
):

    render_sets = []
    n = len(gamma_sets)

    if show:
        fig, ax = plt.subplots(1, n, figsize=(6*n,6))
        if n == 1:
            ax = [ax]

    for i in range(n):

        x = gamma_sets[i].copy().astype(np.float32)
        x = np.maximum(x, 0.0)

        # ======================================================
        # SHARED STATS
        # ======================================================
        lum = x.mean(axis=2)
        mu  = float(lum.mean())
        hi  = float((lum > 0.85).mean())
        lo  = float((lum < 0.18).mean())

        # ======================================================
        # 📱 PHONE MODE
        # ======================================================
        if mode == "phone":

            # White point
            if hi > 0.10:
                p = 99.85
            elif mu > 0.55:
                p = 99.75
            else:
                p = 99.60

            white = np.percentile(x, p)
            x = np.clip(x / (white + 1e-8), 0, 1)

            # Vibrance
            gray = x.mean(axis=2, keepdims=True)
            sat  = np.std(x, axis=2, keepdims=True)

            vib = (0.68 * vivid) * (1.0 - sat * 2.0)
            vib = np.clip(vib, 0.0, 0.68 * vivid)
            x = x + vib * (x - gray)

            # Saturation
            if mu < 0.30:
                sat_gain = 1.18
            elif hi > 0.10:
                sat_gain = 1.24
            else:
                sat_gain = 1.30

            sat_gain *= vivid
            x = gray + sat_gain * (x - gray)

            # Green boost
            x[:,:,1] *= 1.02

            # Contrast
            contrast = 1.18 if lo > 0.35 else 1.12
            x = np.clip((x - 0.5)*contrast + 0.5, 0, 1)

            # Black
            black = 0.025 if lo > 0.30 else 0.040
            x = np.clip((x - black)/(1.0 - black), 0, 1)

            # Highlight rolloff
            mask = x > 0.92
            x[mask] = 0.92 + (x[mask] - 0.92) * 0.55

            # Rotation (global)
            x = np.rot90(x, rotate_k)

        # ======================================================
        # 📷 DSLR MODE (your exact logic preserved)
        # ======================================================
        elif mode == "dslr":

            # White point
            p = 99.8 if hi > 0.08 else 99.7
            white = np.percentile(x, p)
            x = np.clip(x / (white + 1e-8), 0, 1)

            # Midtone gamma
            if mu < 0.30:
                gamma = 0.96
            elif mu > 0.60:
                gamma = 1.00
            else:
                gamma = 0.98

            x = x ** gamma

            # Vibrance
            gray = x.mean(axis=2, keepdims=True)
            sat  = np.std(x, axis=2, keepdims=True)

            vib = 0.22 * (1.0 - sat * 2.0)
            vib = np.clip(vib, 0.0, 0.22)
            x = x + vib * (x - gray)

            # Saturation
            if mu < 0.30:
                sat_gain = 1.08
            elif hi > 0.10:
                sat_gain = 1.12
            else:
                sat_gain = 1.14

            x = gray + sat_gain * (x - gray)

            # Contrast
            contrast = 1.10 if lo > 0.30 else 1.06
            x = np.clip((x - 0.5)*contrast + 0.5, 0, 1)

            # Black point
            black = 0.05 if lo < 0.20 else 0.025
            x = np.clip((x - black)/(1.0 - black), 0, 1)

            # Warmth fix
            x[:,:,0] *= 1.03
            x[:,:,2] *= 0.97

            if i == 1:
                x = np.rot90(x, 1)


        # ======================================================
        # FINAL SAFE CLAMP
        # ======================================================
        x = np.clip(x, 0, 1).astype(np.float32)
        render_sets.append(x)

        # SHOW
        if show:
            ax[i].imshow(x)
            ax[i].set_title(f"IMG {i+1} ({mode})")
            ax[i].axis("off")

        # DEBUG
        if debug:
            print(f"\nIMG {i+1}")
            print("Mean :", x.mean(axis=(0,1)))
            print("Min  :", x.min())
            print("Max  :", x.max())
            print("Brightness :", mu)

    if show:
        plt.tight_layout()
        plt.show()

    return render_sets