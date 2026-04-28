import numpy as np

# ==========================================================
# EXPOSURE.PY (FIXED PROFESSIONAL VERSION)
# REMOVE EARLY CLIPPING
# Keep float headroom for later Gamma / Tone Mapping
# Only display stage should clip.
# ==========================================================


# ==========================================================
# Helper
# ==========================================================
def exp_display_true(img):
    x = np.maximum(img.astype(np.float32), 0)
    x = x / (x.max() + 1e-8)
    return np.clip(x, 0, 1)


# ==========================================================
# 1. IDENTITY
# ==========================================================
def exp_identity_true(img):
    return img.astype(np.float32).copy()


# ==========================================================
# 2. GLOBAL GAIN
# ==========================================================
def exp_global_gain_true(img, gain=1.35):

    x = img.astype(np.float32).copy()
    x *= gain

    return x


# ==========================================================
# 3. MEAN TARGET
# ==========================================================
def exp_mean_target_true(img, target=0.42):

    x = img.astype(np.float32).copy()

    lum = x.mean(axis=2)
    cur = lum.mean()

    gain = target / (cur + 1e-8)

    x *= gain

    return x


# ==========================================================
# 4. PERCENTILE TARGET
# ==========================================================
def exp_percentile_true(img, percentile=75, target=0.55):

    x = img.astype(np.float32).copy()

    lum = x.mean(axis=2)
    cur = np.percentile(lum, percentile)

    gain = target / (cur + 1e-8)

    x *= gain

    return x


# ==========================================================
# 5. HIGHLIGHT SAFE
# ==========================================================
def exp_highlight_safe_true(
    img,
    target=0.50,
    rolloff=0.75
):

    x = img.astype(np.float32).copy()

    lum = x.mean(axis=2)
    cur = np.percentile(lum, 70)

    gain = target / (cur + 1e-8)

    x *= gain

    # soft compression only (NO hard clip)
    mask = x > rolloff
    x[mask] = rolloff + (x[mask] - rolloff) * 0.35

    return x


# ==========================================================
# 6. ADAPTIVE
# ==========================================================
def exp_adaptive_true(img):

    x = img.astype(np.float32).copy()

    lum = x.mean(axis=2)
    cur = lum.mean()

    if cur < 0.18:
        gain = 2.4
    elif cur < 0.28:
        gain = 1.8
    elif cur < 0.38:
        gain = 1.45
    elif cur < 0.50:
        gain = 1.18
    else:
        gain = 1.0

    x *= gain

    return x


# ==========================================================
# 7. SHADOW LIFT
# ==========================================================
def exp_shadow_lift_true(img, strength=0.55):

    x = img.astype(np.float32).copy()

    lum = x.mean(axis=2)

    gain_map = 1.0 + strength * (1.0 - lum)

    x *= gain_map[..., None]

    return x


__all__ = [
    "exp_identity_true",
    "exp_global_gain_true",
    "exp_mean_target_true",
    "exp_percentile_true",
    "exp_highlight_safe_true",
    "exp_adaptive_true",
    "exp_shadow_lift_true",
    "exp_display_true"
]