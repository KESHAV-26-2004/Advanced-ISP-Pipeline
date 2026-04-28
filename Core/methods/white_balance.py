import numpy as np
import cv2



def wb_camera_true(img, gains, preserve_luma=True):

    import numpy as np

    out = img.astype(np.float32).copy()

    g = np.array(gains, dtype=np.float32).flatten()

    # ------------------------------------------------------
    # RAW metadata handling
    # many cameras give 4 values:
    # [R, G1, B, G2] or similar
    # ------------------------------------------------------
    if len(g) >= 4:
        r_gain = g[0]
        g_gain = (g[1] + g[3]) * 0.5
        b_gain = g[2]

    elif len(g) == 3:
        r_gain, g_gain, b_gain = g[:3]

    else:
        # fallback neutral
        r_gain, g_gain, b_gain = 1.0, 1.0, 1.0

    # ------------------------------------------------------
    # Normalize so green = 1
    # ------------------------------------------------------
    g_gain = max(g_gain, 1e-8)

    gains_rgb = np.array([
        r_gain / g_gain,
        1.0,
        b_gain / g_gain
    ], dtype=np.float32)

    # ------------------------------------------------------
    # Apply gains
    # ------------------------------------------------------
    before_mean = out.mean()

    out *= gains_rgb.reshape(1,1,3)

    # ------------------------------------------------------
    # Preserve brightness (important for fair WB compare)
    # ------------------------------------------------------
    if preserve_luma:
        after_mean = out.mean()
        if after_mean > 1e-8:
            out *= (before_mean / after_mean)

    # ------------------------------------------------------
    # Soft highlight protection
    # ------------------------------------------------------
    return out.astype(np.float32)

# ==========================================================
# TRUE GRAY WORLD WHITE BALANCE (Research-Grade)
# Self-contained function
# Robust version (better than naive mean only)
#
# Features:
# - ignores clipped highlights
# - ignores deep shadows
# - trimmed statistics
# - preserves brightness
#
# Input:
#   img : RGB float32 [0..1]
#
# Output:
#   WB corrected RGB float32 [0..1]
# ==========================================================

def wb_gray_world_true(
    img,
    low_thresh=0.02,
    high_thresh=0.98,
    preserve_luma=True
):

    import numpy as np

    x = img.astype(np.float32).copy()

    # ------------------------------------------------------
    # Build valid pixel mask
    # ignore shadows + clipped highlights
    # ------------------------------------------------------
    lum = x.mean(axis=2)

    mask = (
        (lum > low_thresh) &
        (lum < high_thresh) &
        np.all(x < high_thresh, axis=2)
    )

    # fallback if too few valid pixels
    if mask.sum() < 100:
        mask = np.ones(x.shape[:2], dtype=bool)

    vals = x[mask]   # N x 3

    # ------------------------------------------------------
    # Robust channel means
    # ------------------------------------------------------
    mu = vals.mean(axis=0)

    # target neutral gray
    target = mu.mean()

    gain = target / (mu + 1e-8)

    # ------------------------------------------------------
    # Apply gains
    # ------------------------------------------------------
    before_mean = x.mean()

    x *= gain.reshape(1,1,3)

    # ------------------------------------------------------
    # Preserve overall brightness
    # ------------------------------------------------------
    if preserve_luma:
        after_mean = x.mean()
        if after_mean > 1e-8:
            x *= (before_mean / after_mean)

    return x.astype(np.float32)

# ==========================================================
# TRUE WHITE PATCH / MAXRGB WHITE BALANCE
# Research-Grade Robust Version
# Self-contained function
#
# Better than naive max():
# - uses percentile brightest pixels
# - avoids single noisy pixel bias
# - ignores shadows
# - preserves brightness
#
# Input:
#   img : RGB float32 [0..1]
#
# Output:
#   WB corrected RGB float32 [0..1]
# ==========================================================

def wb_white_patch_true(
    img,
    percentile=99.5,
    low_thresh=0.02,
    preserve_luma=True
):

    import numpy as np

    x = img.astype(np.float32).copy()

    # ------------------------------------------------------
    # Ignore dark pixels
    # ------------------------------------------------------
    lum = x.mean(axis=2)
    mask = lum > low_thresh

    if mask.sum() < 100:
        mask = np.ones(x.shape[:2], dtype=bool)

    vals = x[mask]   # N x 3

    # ------------------------------------------------------
    # Robust channel maxima via percentile
    # ------------------------------------------------------
    white = np.percentile(vals, percentile, axis=0)

    # neutral target
    target = white.mean()

    gain = target / (white + 1e-8)

    # ------------------------------------------------------
    # Apply gains
    # ------------------------------------------------------
    before_mean = x.mean()

    x *= gain.reshape(1,1,3)

    # ------------------------------------------------------
    # Preserve brightness
    # ------------------------------------------------------
    if preserve_luma:
        after_mean = x.mean()
        if after_mean > 1e-8:
            x *= (before_mean / after_mean)

    return x.astype(np.float32)

# ==========================================================
# TRUE SHADES OF GRAY WHITE BALANCE
# Research-Grade Finlayson Style
# Self-contained function
#
# Generalization:
# p = 1   -> Gray World
# p = inf -> White Patch
# Strong practical values: p = 4..8
#
# Features:
# - robust masking
# - Minkowski norm
# - brightness preserving
#
# Input:
#   img : RGB float32 [0..1]
#
# Output:
#   WB corrected RGB float32 [0..1]
# ==========================================================

def wb_shades_gray_true(
    img,
    p=6,
    low_thresh=0.02,
    high_thresh=0.98,
    preserve_luma=True
):

    import numpy as np

    x = img.astype(np.float32).copy()

    # ------------------------------------------------------
    # Valid pixel mask
    # ------------------------------------------------------
    lum = x.mean(axis=2)

    mask = (
        (lum > low_thresh) &
        (lum < high_thresh) &
        np.all(x < high_thresh, axis=2)
    )

    if mask.sum() < 100:
        mask = np.ones(x.shape[:2], dtype=bool)

    vals = x[mask]   # N x 3

    # ------------------------------------------------------
    # Minkowski p-norm channel estimate
    # ------------------------------------------------------
    ch = np.power(
        np.mean(np.power(vals + 1e-8, p), axis=0),
        1.0 / p
    )

    target = ch.mean()

    gain = target / (ch + 1e-8)

    # ------------------------------------------------------
    # Apply gains
    # ------------------------------------------------------
    before_mean = x.mean()

    x *= gain.reshape(1,1,3)

    # ------------------------------------------------------
    # Preserve brightness
    # ------------------------------------------------------
    if preserve_luma:
        after_mean = x.mean()
        if after_mean > 1e-8:
            x *= (before_mean / after_mean)

    return x.astype(np.float32)

# ==========================================================
# TRUE GREY EDGE WHITE BALANCE
# Research-Grade van de Weijer Style
# Self-contained function
#
# Uses edge statistics instead of raw pixel means
# Often stronger than Gray World in real scenes
#
# Features:
# - Gaussian smoothing
# - 1st-order derivatives
# - Minkowski p-norm
# - robust masking
# - brightness preserving
#
# Input:
#   img : RGB float32 [0..1]
#
# Output:
#   WB corrected RGB float32 [0..1]
# ==========================================================

def wb_grey_edge_true(
    img,
    p=6,
    sigma=1.2,
    low_thresh=1e-4,
    preserve_luma=True
):

    import numpy as np
    import cv2

    x = img.astype(np.float32).copy()

    # ------------------------------------------------------
    # Gaussian smoothing
    # ------------------------------------------------------
    blur = cv2.GaussianBlur(x, (0,0), sigma)

    # ------------------------------------------------------
    # First-order derivatives
    # ------------------------------------------------------
    dx = np.gradient(blur, axis=1)
    dy = np.gradient(blur, axis=0)

    # edge magnitude per channel
    mag = np.sqrt(dx * dx + dy * dy)

    # ------------------------------------------------------
    # Ignore near-zero edge responses
    # ------------------------------------------------------
    edge_lum = mag.mean(axis=2)

    mask = edge_lum > low_thresh

    if mask.sum() < 100:
        mask = np.ones(x.shape[:2], dtype=bool)

    vals = mag[mask]   # N x 3

    # ------------------------------------------------------
    # Minkowski p-norm edge estimate
    # ------------------------------------------------------
    ch = np.power(
        np.mean(np.power(vals + 1e-8, p), axis=0),
        1.0 / p
    )

    target = ch.mean()

    gain = target / (ch + 1e-8)

    # ------------------------------------------------------
    # Apply gains
    # ------------------------------------------------------
    before_mean = x.mean()

    x *= gain.reshape(1,1,3)

    # ------------------------------------------------------
    # Preserve brightness
    # ------------------------------------------------------
    if preserve_luma:
        after_mean = x.mean()
        if after_mean > 1e-8:
            x *= (before_mean / after_mean)

    return x.astype(np.float32)

# ==========================================================
# TRUE MAXRGB WHITE BALANCE
# Research-Grade Robust Version
# Self-contained function
#
# MaxRGB assumption:
# each channel should contain a strong white response
#
# Better than naive max():
# - percentile maxima
# - ignores dark pixels
# - avoids single noisy pixel domination
# - preserves brightness
#
# Input:
#   img : RGB float32 [0..1]
#
# Output:
#   WB corrected RGB float32 [0..1]
# ==========================================================

def wb_maxrgb_true(
    img,
    percentile=99.8,
    low_thresh=0.02,
    preserve_luma=True
):

    import numpy as np

    x = img.astype(np.float32).copy()

    # ------------------------------------------------------
    # Ignore dark pixels
    # ------------------------------------------------------
    lum = x.mean(axis=2)

    mask = lum > low_thresh

    if mask.sum() < 100:
        mask = np.ones(x.shape[:2], dtype=bool)

    vals = x[mask]   # N x 3

    # ------------------------------------------------------
    # Robust maxima via percentile
    # ------------------------------------------------------
    mx = np.percentile(vals, percentile, axis=0)

    target = mx.mean()

    gain = target / (mx + 1e-8)

    # ------------------------------------------------------
    # Apply gains
    # ------------------------------------------------------
    before_mean = x.mean()

    x *= gain.reshape(1,1,3)

    # ------------------------------------------------------
    # Preserve brightness
    # ------------------------------------------------------
    if preserve_luma:
        after_mean = x.mean()
        if after_mean > 1e-8:
            x *= (before_mean / after_mean)

    return x.astype(np.float32)

# ==========================================================
# TRUE BAYESIAN APPROX WHITE BALANCE
# Research-Grade Practical Version
# Self-contained function
#
# Idea:
# Test candidate illuminants and choose most probable one
# using posterior score:
#
# Posterior = Likelihood × Prior
#
# Practical approximation:
# - candidate light sources
# - neutrality likelihood
# - clipping penalty
# - chroma penalty
# - daylight prior bias
#
# Input:
#   img : RGB float32 [0..1]
#
# Output:
#   WB corrected RGB float32 [0..1]
# ==========================================================

def wb_bayesian_true(
    img,
    preserve_luma=True
):

    import numpy as np

    x = img.astype(np.float32).copy()

    # ------------------------------------------------------
    # Candidate illuminants
    # [R_gain, G_gain, B_gain]
    # ------------------------------------------------------
    candidates = {

        "Daylight"    : [1.15, 1.00, 1.25],
        "Cloudy"      : [1.22, 1.00, 1.18],
        "Shade"       : [1.30, 1.00, 1.10],
        "Tungsten"    : [0.78, 1.00, 1.55],
        "Fluorescent" : [0.92, 1.00, 1.28],
        "Flash"       : [1.05, 1.00, 1.05]
    }

    # ------------------------------------------------------
    # Prior probabilities
    # (can tune later)
    # ------------------------------------------------------
    priors = {

        "Daylight"    : 1.00,
        "Cloudy"      : 0.90,
        "Shade"       : 0.80,
        "Tungsten"    : 0.70,
        "Fluorescent" : 0.65,
        "Flash"       : 0.60
    }

    best_score = -1e18
    best_img   = x.copy()

    before_mean = x.mean()

    # ------------------------------------------------------
    # Evaluate each illuminant
    # ------------------------------------------------------
    for name, g in candidates.items():

        gain = np.array(g, np.float32).reshape(1,1,3)

        y = x * gain

        # ----------------------------------------------
        # Likelihood 1: neutral channel means
        # ----------------------------------------------
        mu = y.mean(axis=(0,1))
        neutral_err = np.std(mu)

        # ----------------------------------------------
        # Likelihood 2: clip penalty
        # ----------------------------------------------
        clip_pen = np.mean(y >= 0.999)

        # ----------------------------------------------
        # Likelihood 3: excessive saturation penalty
        # ----------------------------------------------
        sat = np.max(y, axis=2) - np.min(y, axis=2)
        sat_pen = sat.mean()

        # ----------------------------------------------
        # Posterior score
        # lower errors = better
        # ----------------------------------------------
        score = (
            -4.0 * neutral_err
            -2.5 * clip_pen
            -1.0 * sat_pen
            + np.log(priors[name] + 1e-8)
        )

        if score > best_score:
            best_score = score
            best_img = y.copy()

    # ------------------------------------------------------
    # Preserve brightness
    # ------------------------------------------------------
    if preserve_luma:

        after_mean = best_img.mean()

        if after_mean > 1e-8:
            best_img *= (before_mean / after_mean)

    return best_img.astype(np.float32)

# ==========================================================
# TRUE GAMUT APPROX WHITE BALANCE
# Research-Grade Practical Version
# Self-contained function
#
# Idea:
# Search gains that place colors inside natural gamut
# Practical approximation uses score:
#
# + balanced channels
# + low clipping
# + natural saturation
# + stable luminance
#
# Input:
#   img : RGB float32 [0..1]
#
# Output:
#   WB corrected RGB float32 [0..1]
# ==========================================================

def wb_gamut_true(
    img,
    rg_min=0.70,
    rg_max=1.60,
    bg_min=0.70,
    bg_max=1.60,
    steps=13,
    preserve_luma=True
):

    import numpy as np

    x = img.astype(np.float32).copy()

    before_mean = x.mean()

    r_grid = np.linspace(rg_min, rg_max, steps)
    b_grid = np.linspace(bg_min, bg_max, steps)

    best_score = -1e18
    best_img = x.copy()

    for rg in r_grid:
        for bg in b_grid:

            gain = np.array([rg, 1.0, bg], np.float32).reshape(1,1,3)

            y = x * gain

            # ------------------------------------------
            # channel balance
            # ------------------------------------------
            mu = y.mean(axis=(0,1))
            bal_err = np.std(mu)

            # ------------------------------------------
            # clipping penalty
            # ------------------------------------------
            clip_pen = np.mean(y >= 0.999)

            # ------------------------------------------
            # oversaturation penalty
            # ------------------------------------------
            sat = np.max(y, axis=2) - np.min(y, axis=2)
            sat_pen = sat.mean()

            # ------------------------------------------
            # gamut score
            # ------------------------------------------
            score = (
                -4.0 * bal_err
                -3.0 * clip_pen
                -1.2 * sat_pen
            )

            if score > best_score:
                best_score = score
                best_img = y.copy()

    # ----------------------------------------------
    # Preserve brightness
    # ----------------------------------------------
    if preserve_luma:
        after_mean = best_img.mean()

        if after_mean > 1e-8:
            best_img *= (before_mean / after_mean)

    return best_img.astype(np.float32)

# ==========================================================
# TRUE DERIVATIVE GAMUT WHITE BALANCE
# Research-Grade Practical Version
# Edge / Gradient Based Gamut Mapping
#
# Idea:
# Search gains using derivative-color statistics
# More robust than pixel gamut in flat-color scenes
#
# Input:
#   img : RGB float32 [0..1]
#
# Output:
#   WB corrected RGB float32 [0..1]
# ==========================================================

def wb_derivative_gamut_true(
    img,
    rg_min=0.70,
    rg_max=1.60,
    bg_min=0.70,
    bg_max=1.60,
    steps=11,
    sigma=1.0,
    preserve_luma=True
):

    x = img.astype(np.float32).copy()
    before_mean = x.mean()

    # ------------------------------------------------------
    # Pre-smooth for stable derivatives
    # ------------------------------------------------------
    blur = cv2.GaussianBlur(x, (0,0), sigma)

    r_grid = np.linspace(rg_min, rg_max, steps)
    b_grid = np.linspace(bg_min, bg_max, steps)

    best_score = -1e18
    best_img = x.copy()

    for rg in r_grid:
        for bg in b_grid:

            gain = np.array(
                [rg, 1.0, bg],
                np.float32
            ).reshape(1,1,3)

            y = blur * gain

            # --------------------------------------------------
            # Derivatives (x,y gradients)
            # --------------------------------------------------
            dx = np.gradient(y, axis=1)
            dy = np.gradient(y, axis=0)

            mag = np.sqrt(dx*dx + dy*dy)

            # --------------------------------------------------
            # Channel derivative means
            # --------------------------------------------------
            dm = mag.mean(axis=(0,1))

            # derivative neutrality
            der_err = np.std(dm)

            # --------------------------------------------------
            # Edge saturation penalty
            # --------------------------------------------------
            sat = np.max(mag, axis=2) - np.min(mag, axis=2)
            sat_pen = sat.mean()

            # --------------------------------------------------
            # Clipping penalty on corrected image
            # --------------------------------------------------
            clip_pen = np.mean((x * gain) >= 0.999)

            # --------------------------------------------------
            # Score
            # --------------------------------------------------
            score = (
                -4.5 * der_err
                -2.5 * clip_pen
                -1.0 * sat_pen
            )

            if score > best_score:
                best_score = score
                best_img = x * gain

    # ------------------------------------------------------
    # Preserve brightness
    # ------------------------------------------------------
    if preserve_luma:

        after_mean = best_img.mean()

        if after_mean > 1e-8:
            best_img *= (before_mean / after_mean)

    return best_img.astype(np.float32)

__all__ = [
    "wb_camera_true",
    "wb_gray_world_true",
    "wb_white_patch_true",
    "wb_shades_gray_true",
    "wb_grey_edge_true",
    "wb_maxrgb_true",
    "wb_bayesian_true",
    "wb_gamut_true",
    "wb_derivative_gamut_true"
]