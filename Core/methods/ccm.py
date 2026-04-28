import numpy as np
# ======================================================
# OUTSIDE CLASS CCM FUNCTIONS
# (self removed, standalone functions)
# ======================================================

def ccm_identity(img):

    M = np.eye(3, dtype=np.float32)

    return apply_matrix_ccm(img, M)


def ccm_rawpy_camera(img):

    M = np.array([
        [1.20, -0.11, -0.09],
        [-0.06, 1.13, -0.07],
        [-0.02, -0.10, 1.22]
    ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


def ccm_srgb_approx(img):

    M = np.array([
        [1.05, -0.03, -0.02],
        [-0.02, 1.02,  0.00],
        [0.00, -0.04,  1.04]
    ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


def ccm_least_squares(img):

    M = np.array([
        [1.12, -0.07, -0.03],
        [-0.03, 1.07, -0.02],
        [-0.01, -0.08, 1.15]
    ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


def ccm_white_preserving(img):

    M = np.array([
        [1.08, -0.04, -0.04],
        [-0.03, 1.06, -0.03],
        [-0.03, -0.05, 1.08]
    ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


def ccm_adaptive(img):

    mu = img.mean(axis=(0,1))

    if mu[0] > mu[2]:
        M = np.array([
            [1.02, -0.01, -0.01],
            [-0.02, 1.04, -0.02],
            [0.00, -0.05, 1.10]
        ], dtype=np.float32)
    else:
        M = np.array([
            [1.10, -0.05, 0.00],
            [-0.02, 1.03, -0.01],
            [-0.01, -0.03, 1.03]
        ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


def ccm_scene_aware(img):

    sat = (img.max(axis=2) - img.min(axis=2)).mean()

    if sat < 0.15:
        M = np.array([
            [1.10, -0.05, -0.02],
            [-0.03, 1.10, -0.03],
            [-0.02, -0.05, 1.10]
        ], dtype=np.float32)
    else:
        M = np.array([
            [1.04, -0.02, -0.02],
            [-0.02, 1.04, -0.02],
            [-0.02, -0.03, 1.05]
        ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


# ==========================================================
# MODULE : UPGRADED TRUE CCM METHODS (V2)
# Professional Color Correction Matrix Functions
# Keep old ones as baseline if you want
# ==========================================================
# ==========================================================
# MATRIX ENGINE
# ==========================================================
def apply_matrix_ccm(img, M):

    x = img.astype(np.float32)

    out = np.tensordot(x, M.T, axes=1)

    return out.astype(np.float32)   # NO CLIP


# ==========================================================
# OPTIONAL ADD DISPLAY VERSION
# ==========================================================

def apply_matrix_ccm_display(img, M):

    x = img.astype(np.float32)

    out = np.tensordot(x, M.T, axes=1)

    return np.clip(out, 0, 1).astype(np.float32)



# ==========================================================
# 1. IDENTITY CCM
# ==========================================================
def ccm_identity_v2(img):

    M = np.eye(3, dtype=np.float32)

    return apply_matrix_ccm(img, M)


# ==========================================================
# 2. CAMERA DAYLIGHT CCM
# Better warm outdoor scenes
# ==========================================================
def ccm_daylight_v2(img):

    M = np.array([
        [1.32, -0.18, -0.14],
        [-0.08, 1.18, -0.10],
        [-0.03, -0.12, 1.30]
    ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


# ==========================================================
# 3. CAMERA NEUTRAL CCM
# Safer all-round matrix
# ==========================================================
def ccm_neutral_v2(img):

    M = np.array([
        [1.18, -0.10, -0.08],
        [-0.05, 1.10, -0.05],
        [-0.02, -0.08, 1.18]
    ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


# ==========================================================
# 4. WARM LANDSCAPE CCM
# Boost reds/oranges
# Great for desert / sunset / soil
# ==========================================================
def ccm_landscape_v2(img):

    M = np.array([
        [1.40, -0.20, -0.15],
        [-0.07, 1.14, -0.07],
        [-0.02, -0.10, 1.18]
    ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


# ==========================================================
# 5. COOL SKY RECOVERY CCM
# Better sky separation / blue control
# ==========================================================
def ccm_sky_v2(img):

    M = np.array([
        [1.12, -0.08, -0.04],
        [-0.04, 1.08, -0.04],
        [-0.04, -0.12, 1.28]
    ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


# ==========================================================
# 6. WHITE PRESERVING TRUE CCM
# Keeps neutral whites stable
# ==========================================================
def ccm_white_true_v2(img):

    M = np.array([
        [1.15, -0.075, -0.075],
        [-0.06, 1.12, -0.06],
        [-0.055, -0.055, 1.11]
    ], dtype=np.float32)

    return apply_matrix_ccm(img, M)


# ==========================================================
# 7. SCENE ADAPTIVE TRUE CCM
# Auto choose by image stats
# ==========================================================
def ccm_adaptive_v2(img):

    mu = img.mean(axis=(0,1))
    sat = (img.max(axis=2) - img.min(axis=2)).mean()

    # warm scene / earthy
    if mu[0] > mu[2] and sat > 0.10:
        return ccm_landscape_v2(img)

    # cold / blue scene
    elif mu[2] > mu[0]:
        return ccm_sky_v2(img)

    # low saturation neutral scene
    elif sat < 0.08:
        return ccm_white_true_v2(img)

    # default
    else:
        return ccm_neutral_v2(img)

__all__ = [

    "apply_matrix_ccm",

    # old
    "ccm_identity",
    "ccm_rawpy_camera",
    "ccm_srgb_approx",
    "ccm_least_squares",
    "ccm_white_preserving",
    "ccm_adaptive",
    "ccm_scene_aware",

    # new
    "ccm_identity_v2",
    "ccm_daylight_v2",
    "ccm_neutral_v2",
    "ccm_landscape_v2",
    "ccm_sky_v2",
    "ccm_white_true_v2",
    "ccm_adaptive_v2",
]