# ==========================================================
# GAMMA.PY (FIXED PROFESSIONAL VERSION)
# Gamma is usually near-final stage.
# We should preserve values >1 using soft handling,
# not hard clip inputs immediately.
# Negative values clamped to 0 only.
# ==========================================================

import numpy as np


# ==========================================================
# Helper: safe positive input
# ==========================================================
def _pos(img):
    return np.maximum(img.astype(np.float32), 0.0)


# ==========================================================
# 1. IDENTITY
# ==========================================================
def gamma_identity_true(img):

    return _pos(img)


# ==========================================================
# 2. GAMMA 2.2
# Values >1 preserved naturally
# ==========================================================
def gamma_22_true(img):

    x = _pos(img)

    return np.power(x, 1.0 / 2.2)


# ==========================================================
# 3. GAMMA 2.4
# ==========================================================
def gamma_24_true(img):

    x = _pos(img)

    return np.power(x, 1.0 / 2.4)


# ==========================================================
# 4. sRGB TRUE
# For >1 values use power branch
# ==========================================================
def gamma_srgb_true(img):

    x = _pos(img)

    # dark control
    #x = x ** 1.18

    out = np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(x, 1/2.4) - 0.055
    )

    return out.astype(np.float32)


# ==========================================================
# 5. BT709
# ==========================================================
def gamma_bt709_true(img):

    x = _pos(img)

    out = np.where(
        x < 0.018,
        4.5 * x,
        1.099 * np.power(x, 0.45) - 0.099
    )

    return out.astype(np.float32)


# ==========================================================
# 6. ADAPTIVE
# ==========================================================
def gamma_adaptive_true(img):

    x = _pos(img)

    mu = np.clip(x.mean(), 0, 1)

    if mu < 0.20:
        g = 2.6
    elif mu < 0.35:
        g = 2.4
    elif mu < 0.50:
        g = 2.2
    else:
        g = 2.0

    return np.power(x, 1.0 / g)


# ==========================================================
# 7. FILMIC
# Proper tone compression first
# ==========================================================
def gamma_filmic_true(img):

    x = _pos(img)

    # compress all HDR values smoothly
    x = x / (1.0 + x)

    x = np.power(x, 1.0 / 2.2)

    return x.astype(np.float32)


# ==========================================================
# DISPLAY HELPER
# Use only for plt.imshow
# ==========================================================
def gamma_display_true(img):

    x = _pos(img)

    x = x / (x.max() + 1e-8)

    return np.clip(x, 0, 1)


__all__ = [
    "gamma_identity_true",
    "gamma_22_true",
    "gamma_24_true",
    "gamma_srgb_true",
    "gamma_bt709_true",
    "gamma_adaptive_true",
    "gamma_filmic_true",
    "gamma_display_true"
]