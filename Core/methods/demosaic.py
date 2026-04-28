import numpy as np
import cv2
import torch
import torch.nn as nn
import os
import gc
from scipy.ndimage import uniform_filter

#CELL 3
def demosaic_nearest(raw_img, pattern):

    h, w = raw_img.shape

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    # ------------------------------------------------------
    # Build CFA index map (vectorized)
    # ------------------------------------------------------
    idx = np.tile(pattern, (h//2 + 1, w//2 + 1))[:h, :w]

    # ------------------------------------------------------
    # Put known sensor values
    # 0 = R, 1/3 = G, 2 = B
    # ------------------------------------------------------
    rgb[:, :, 0][idx == 0] = raw_img[idx == 0]

    gmask = (idx == 1) | (idx == 3)
    rgb[:, :, 1][gmask] = raw_img[gmask]

    rgb[:, :, 2][idx == 2] = raw_img[idx == 2]

    # ------------------------------------------------------
    # Nearest fill using dilation
    # ------------------------------------------------------
    kernel = np.ones((3,3), np.uint8)

    rgb[:, :, 0] = cv2.dilate(rgb[:, :, 0], kernel)
    rgb[:, :, 1] = cv2.dilate(rgb[:, :, 1], kernel)
    rgb[:, :, 2] = cv2.dilate(rgb[:, :, 2], kernel)

    return rgb.astype(np.float32)

# ==========================================================
# MHC v2 (Paper-faithful Improved)
# Malvar-He-Cutler upgraded version
# Auto Bayer Pattern Support
# Better green subtype detection
# Better border handling
# ==========================================================

def demosaic_true_mhc_v2(raw_img, pattern):
    import numpy as np
    import cv2

    raw = raw_img.astype(np.float32)
    h, w = raw.shape

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    # ------------------------------------------------------
    # CFA MAP
    # ------------------------------------------------------
    idx = np.tile(pattern, (h//2 + 1, w//2 + 1))[:h, :w]

    mask_r = (idx == 0)
    mask_b = (idx == 2)
    mask_g = (idx == 1) | (idx == 3)

    rgb[:, :, 0][mask_r] = raw[mask_r]
    rgb[:, :, 1][mask_g] = raw[mask_g]
    rgb[:, :, 2][mask_b] = raw[mask_b]

    # ------------------------------------------------------
    # Official MHC 5x5 Kernels
    # ------------------------------------------------------

    # Green at R/B
    k_g = np.array([
        [0, 0,-1, 0, 0],
        [0, 0, 2, 0, 0],
        [-1,2, 4, 2,-1],
        [0, 0, 2, 0, 0],
        [0, 0,-1, 0, 0]
    ], np.float32) / 8.0

    # Red/Blue at G (horizontal)
    k_h = np.array([
        [0, 0, 0.5,0, 0],
        [0,-1, 0,-1,0],
        [-1,4, 5,4,-1],
        [0,-1, 0,-1,0],
        [0, 0,0.5,0,0]
    ], np.float32) / 8.0

    # vertical
    k_v = k_h.T

    # diagonal (R@B / B@R)
    k_d = np.array([
        [0, 0,-1.5,0, 0],
        [0, 2, 0, 2, 0],
        [-1.5,0, 6,0,-1.5],
        [0, 2, 0, 2, 0],
        [0, 0,-1.5,0,0]
    ], np.float32) / 8.0

    # ------------------------------------------------------
    # Convolution responses
    # ------------------------------------------------------
    g_est = cv2.filter2D(raw, -1, k_g, borderType=cv2.BORDER_REFLECT101)
    h_est = cv2.filter2D(raw, -1, k_h, borderType=cv2.BORDER_REFLECT101)
    v_est = cv2.filter2D(raw, -1, k_v, borderType=cv2.BORDER_REFLECT101)
    d_est = cv2.filter2D(raw, -1, k_d, borderType=cv2.BORDER_REFLECT101)

    # ------------------------------------------------------
    # Fill Green at R/B
    # ------------------------------------------------------
    rb_mask = mask_r | mask_b
    rgb[:, :, 1][rb_mask] = g_est[rb_mask]

    # ------------------------------------------------------
    # True Green subtype detection:
    # green pixel adjacent to red horizontally?
    # ------------------------------------------------------

    left  = np.roll(idx,  1, axis=1)
    right = np.roll(idx, -1, axis=1)
    up    = np.roll(idx,  1, axis=0)
    down  = np.roll(idx, -1, axis=0)

    # Green where horizontal neighbors are red
    g_red_h = mask_g & ((left == 0) | (right == 0))

    # Green where vertical neighbors are red
    g_red_v = mask_g & ((up == 0) | (down == 0))

    # ------------------------------------------------------
    # At green pixels:
    # if red horizontal => use horizontal for R, vertical for B
    # if red vertical   => use vertical for R, horizontal for B
    # ------------------------------------------------------

    rgb[:, :, 0][g_red_h] = h_est[g_red_h]
    rgb[:, :, 2][g_red_h] = v_est[g_red_h]

    rgb[:, :, 0][g_red_v] = v_est[g_red_v]
    rgb[:, :, 2][g_red_v] = h_est[g_red_v]

    # ------------------------------------------------------
    # Diagonal opposite colors
    # ------------------------------------------------------
    rgb[:, :, 0][mask_b] = d_est[mask_b]
    rgb[:, :, 2][mask_r] = d_est[mask_r]

    return rgb.astype(np.float32)

# ==========================================================
# TRUE HAMILTON-ADAMS (STRICT TWEAK VERSION)
# Faster CPU execution
# Preserves original behavior as closely as possible
# No blur added
# Same valid region (2 ... h-3, 2 ... w-3)
# Same formulas
# ==========================================================

def demosaic_true_hamilton(raw_img, pattern):

    import numpy as np
    import cv2

    raw = raw_img.astype(np.float32, copy=False)
    h, w = raw.shape

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    # ------------------------------------------------------
    # CFA MAP
    # ------------------------------------------------------
    idx = np.tile(pattern, (h // 2 + 1, w // 2 + 1))[:h, :w]

    mask_r = (idx == 0)
    mask_b = (idx == 2)
    mask_g = (idx == 1) | (idx == 3)
    rb_mask = mask_r | mask_b

    # ------------------------------------------------------
    # KNOWN VALUES
    # ------------------------------------------------------
    rgb[:, :, 0][mask_r] = raw[mask_r]
    rgb[:, :, 1][mask_g] = raw[mask_g]
    rgb[:, :, 2][mask_b] = raw[mask_b]

    # ======================================================
    # STEP 1 : GREEN INTERPOLATION
    # Strict valid interior only
    # ======================================================

    G = rgb[:, :, 1].copy()

    # interior slices
    c  = raw[2:-2, 2:-2]

    L1 = raw[2:-2, 1:-3]
    R1 = raw[2:-2, 3:-1]
    U1 = raw[1:-3, 2:-2]
    D1 = raw[3:-1, 2:-2]

    L2 = raw[2:-2, 0:-4]
    R2 = raw[2:-2, 4:  ]
    U2 = raw[0:-4, 2:-2]
    D2 = raw[4:  , 2:-2]

    # same formulas
    gh = (L1 + R1) * 0.5 + (2*c - L2 - R2) * 0.25
    gv = (U1 + D1) * 0.5 + (2*c - U2 - D2) * 0.25

    dh = np.abs(L1 - R1) + np.abs(2*c - L2 - R2)
    dv = np.abs(U1 - D1) + np.abs(2*c - U2 - D2)

    interior_rb = rb_mask[2:-2, 2:-2]

    use_h = interior_rb & (dh < dv)
    use_v = interior_rb & (dv < dh)
    use_b = interior_rb & ~(use_h | use_v)

    Gc = G[2:-2, 2:-2]

    Gc[use_h] = gh[use_h]
    Gc[use_v] = gv[use_v]
    Gc[use_b] = ((gh + gv) * 0.5)[use_b]

    G[2:-2, 2:-2] = Gc

    rgb[:, :, 1] = G

    # ======================================================
    # STEP 2 : COLOR DIFFERENCE INTERPOLATION
    # Same as original
    # ======================================================

    RG = np.zeros((h, w), dtype=np.float32)
    BG = np.zeros((h, w), dtype=np.float32)

    RG[mask_r] = raw[mask_r] - G[mask_r]
    BG[mask_b] = raw[mask_b] - G[mask_b]

    RG = cv2.blur(RG, (3, 3))
    BG = cv2.blur(BG, (3, 3))

    R = G.copy()
    B = G.copy()

    R[~mask_r] += RG[~mask_r]
    B[~mask_b] += BG[~mask_b]

    R[mask_r] = raw[mask_r]
    B[mask_b] = raw[mask_b]

    rgb[:, :, 0] = R
    rgb[:, :, 2] = B

    return rgb.astype(np.float32)

# ==========================================================
# TRUE LMMSE DEMOSAIC (Strongest Practical Full Version)
# Non-directional statistical LMMSE baseline
# Auto Bayer pattern support
# Jupyter Ready
# Input : raw_img float32 [0..1]
#         pattern rawpy 2x2 pattern
# Output: RGB float32 [0..1]
# ==========================================================

def demosaic_lmmse_true(raw_img, pattern):

    raw = raw_img.astype(np.float32)
    h, w = raw.shape

    # ------------------------------------------------------
    # CFA MAP
    # ------------------------------------------------------
    idx = np.tile(pattern, (h//2 + 1, w//2 + 1))[:h, :w]

    mask_r = (idx == 0)
    mask_g = (idx == 1) | (idx == 3)
    mask_b = (idx == 2)

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    rgb[:,:,0][mask_r] = raw[mask_r]
    rgb[:,:,1][mask_g] = raw[mask_g]
    rgb[:,:,2][mask_b] = raw[mask_b]

    # ------------------------------------------------------
    # STEP 1 : Green at R/B sites using multi-neighbor model
    # ------------------------------------------------------

    # axial neighbors
    left  = np.roll(raw,  1, axis=1)
    right = np.roll(raw, -1, axis=1)
    up    = np.roll(raw,  1, axis=0)
    down  = np.roll(raw, -1, axis=0)

    # second ring
    left2  = np.roll(raw,  2, axis=1)
    right2 = np.roll(raw, -2, axis=1)
    up2    = np.roll(raw,  2, axis=0)
    down2  = np.roll(raw, -2, axis=0)

    # Laplacian corrected directional estimates
    gh = (left + right)/2.0 + (2*raw - left2 - right2)/4.0
    gv = (up   + down )/2.0 + (2*raw - up2   - down2 )/4.0

    # isotropic candidate
    g0 = (left + right + up + down) * 0.25

    # local statistics
    vh = uniform_filter((gh - raw)**2, size=7)
    vv = uniform_filter((gv - raw)**2, size=7)
    v0 = uniform_filter((g0 - raw)**2, size=7)

    # LMMSE inverse variance fusion
    wh = 1.0 / (vh + 1e-4)
    wv = 1.0 / (vv + 1e-4)
    w0 = 1.0 / (v0 + 1e-4)

    g_est = (wh*gh + wv*gv + w0*g0) / (wh + wv + w0)

    rb_mask = mask_r | mask_b
    rgb[:,:,1][rb_mask] = g_est[rb_mask]

    G = rgb[:,:,1]

    # ------------------------------------------------------
    # STEP 2 : Chroma residual estimation
    # ------------------------------------------------------

    RG = np.zeros((h,w), dtype=np.float32)
    BG = np.zeros((h,w), dtype=np.float32)

    RG[mask_r] = G[mask_r] - raw[mask_r]
    BG[mask_b] = G[mask_b] - raw[mask_b]

    # statistical smoothing of residuals
    RGm = uniform_filter(RG, size=5)
    BGm = uniform_filter(BG, size=5)

    RGv = uniform_filter((RG - RGm)**2, size=5)
    BGv = uniform_filter((BG - BGm)**2, size=5)

    wr = 1.0 / (RGv + 1e-4)
    wb = 1.0 / (BGv + 1e-4)

    RG_hat = uniform_filter(RG * wr, size=5) / (uniform_filter(wr, size=5) + 1e-6)
    BG_hat = uniform_filter(BG * wb, size=5) / (uniform_filter(wb, size=5) + 1e-6)

    # reconstruct channels
    R = G - RG_hat
    B = G - BG_hat

    R[mask_r] = raw[mask_r]
    B[mask_b] = raw[mask_b]

    rgb[:,:,0] = R
    rgb[:,:,2] = B

    return rgb.astype(np.float32)

# ==========================================================
# TRUE DLMMSE (Zhang-Wu Inspired Professional Version)
# Auto Bayer Pattern Support
# Jupyter Ready
# Input : raw_img float32 [0..1]
#         pattern rawpy 2x2 pattern
# Output: RGB float32 [0..1]
# ==========================================================

def demosaic_dlmmse_true(raw_img, pattern):

    raw = raw_img.astype(np.float32)
    h, w = raw.shape

    # ------------------------------------------------------
    # CFA map
    # ------------------------------------------------------
    idx = np.tile(pattern, (h//2 + 1, w//2 + 1))[:h, :w]

    mask_r = (idx == 0)
    mask_g = (idx == 1) | (idx == 3)
    mask_b = (idx == 2)

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    rgb[:,:,0][mask_r] = raw[mask_r]
    rgb[:,:,1][mask_g] = raw[mask_g]
    rgb[:,:,2][mask_b] = raw[mask_b]

    # ------------------------------------------------------
    # STEP 1 : Directional estimates of Green
    # ------------------------------------------------------

    # horizontal green estimate
    Gh = (
        np.roll(raw, 1, axis=1) +
        np.roll(raw,-1, axis=1)
    ) * 0.5

    # vertical green estimate
    Gv = (
        np.roll(raw, 1, axis=0) +
        np.roll(raw,-1, axis=0)
    ) * 0.5

    # second-order correction
    Gh += (2*raw - np.roll(raw,2,1) - np.roll(raw,-2,1)) * 0.25
    Gv += (2*raw - np.roll(raw,2,0) - np.roll(raw,-2,0)) * 0.25

    # ------------------------------------------------------
    # Difference signals
    # ------------------------------------------------------
    Dh = Gh - raw
    Dv = Gv - raw

    # ------------------------------------------------------
    # LMMSE denoise (window radius ~4)
    # ------------------------------------------------------
    mean_h = uniform_filter(Dh, size=9)
    mean_v = uniform_filter(Dv, size=9)

    var_h = uniform_filter((Dh - mean_h)**2, size=9)
    var_v = uniform_filter((Dv - mean_v)**2, size=9)

    noise_h = uniform_filter((Dh - mean_h)**2, size=5)
    noise_v = uniform_filter((Dv - mean_v)**2, size=5)

    gain_h = var_h / (var_h + noise_h + 1e-4)
    gain_v = var_v / (var_v + noise_v + 1e-4)

    Dh_hat = mean_h + gain_h * (Dh - mean_h)
    Dv_hat = mean_v + gain_v * (Dv - mean_v)

    # ------------------------------------------------------
    # Fusion horizontal / vertical
    # ------------------------------------------------------
    err_h = np.abs(Dh - Dh_hat)
    err_v = np.abs(Dv - Dv_hat)

    wh = 1.0 / (err_h + 1e-4)
    wv = 1.0 / (err_v + 1e-4)

    D = (wh * Dh_hat + wv * Dv_hat) / (wh + wv)

    # ------------------------------------------------------
    # Green reconstruction
    # ------------------------------------------------------
    rb_mask = mask_r | mask_b
    rgb[:,:,1][rb_mask] = raw[rb_mask] + D[rb_mask]

    G = rgb[:,:,1]

    # ------------------------------------------------------
    # STEP 2 : Recover Red / Blue via difference domain
    # ------------------------------------------------------
    RG = np.zeros((h,w), dtype=np.float32)
    BG = np.zeros((h,w), dtype=np.float32)

    RG[mask_r] = G[mask_r] - raw[mask_r]
    BG[mask_b] = G[mask_b] - raw[mask_b]

    # smooth interpolate residuals
    RG = cv2.GaussianBlur(RG, (5,5), 0)
    BG = cv2.GaussianBlur(BG, (5,5), 0)

    R = G - RG
    B = G - BG

    R[mask_r] = raw[mask_r]
    B[mask_b] = raw[mask_b]

    rgb[:,:,0] = R
    rgb[:,:,2] = B

    return rgb.astype(np.float32)

# ==========================================================
# TRUE MENON DDFAPD (Optimized Pro Version + Paper Refinement)
# Menon / Andriani / Calvagno 2007 inspired
# Fast NumPy/OpenCV implementation
# Auto Bayer Pattern Support
# Includes refining stage
#
# Input : raw_img float32 [0..1]
#         pattern rawpy 2x2 CFA map
# Output: RGB float32 [0..1]
# ==========================================================

def demosaic_menon_true(raw_img, pattern):

    raw = raw_img.astype(np.float32)
    h, w = raw.shape

    # ------------------------------------------------------
    # CFA MAP
    # ------------------------------------------------------
    idx = np.tile(pattern, (h//2 + 1, w//2 + 1))[:h, :w]

    mask_r = (idx == 0)
    mask_b = (idx == 2)
    mask_g = (idx == 1) | (idx == 3)

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    rgb[:,:,0][mask_r] = raw[mask_r]
    rgb[:,:,1][mask_g] = raw[mask_g]
    rgb[:,:,2][mask_b] = raw[mask_b]

    # ======================================================
    # STEP 1 : Directional Green Interpolation
    # Paper 5-tap FIR style
    # ======================================================

    left  = np.roll(raw,  1, axis=1)
    right = np.roll(raw, -1, axis=1)
    up    = np.roll(raw,  1, axis=0)
    down  = np.roll(raw, -1, axis=0)

    left2  = np.roll(raw,  2, axis=1)
    right2 = np.roll(raw, -2, axis=1)
    up2    = np.roll(raw,  2, axis=0)
    down2  = np.roll(raw, -2, axis=0)

    # Menon paper Eq-like estimates
    Gh = (left + right)/2.0 + (2*raw - left2 - right2)/4.0
    Gv = (up   + down )/2.0 + (2*raw - up2   - down2 )/4.0

    # ------------------------------------------------------
    # STEP 2 : Decision using chroma gradient classifiers
    # Optimized practical version
    # ------------------------------------------------------

    dh = np.abs(left - right) + np.abs(2*raw - left2 - right2)
    dv = np.abs(up   - down ) + np.abs(2*raw - up2   - down2 )

    # local accumulation window (paper uses neighborhood)
    dh = cv2.boxFilter(dh, -1, (5,5), normalize=False)
    dv = cv2.boxFilter(dv, -1, (5,5), normalize=False)

    use_h = dh < dv

    G = rgb[:,:,1].copy()
    rb_mask = mask_r | mask_b

    G[rb_mask & use_h ] = Gh[rb_mask & use_h ]
    G[rb_mask & ~use_h] = Gv[rb_mask & ~use_h]

    rgb[:,:,1] = G

    # ======================================================
    # STEP 3 : Red / Blue Reconstruction
    # ======================================================

    # residuals
    RG = np.zeros((h,w), np.float32)
    BG = np.zeros((h,w), np.float32)

    RG[mask_r] = raw[mask_r] - G[mask_r]
    BG[mask_b] = raw[mask_b] - G[mask_b]

    # smooth at green sites
    RGs = cv2.GaussianBlur(RG, (5,5), 0)
    BGs = cv2.GaussianBlur(BG, (5,5), 0)

    R = G + RGs
    B = G + BGs

    # restore known samples
    R[mask_r] = raw[mask_r]
    B[mask_b] = raw[mask_b]

    rgb[:,:,0] = R
    rgb[:,:,2] = B

    # ======================================================
    # STEP 4 : Refinement Stage (Paper Inspired)
    # Replace unknown high frequencies using known channel
    # Fast directional version
    # ======================================================

    lp = np.array([[1,1,1]], np.float32) / 3.0

    # Horizontal LP
    def low_h(x):
        return cv2.filter2D(x, -1, lp, borderType=cv2.BORDER_REFLECT101)

    # Vertical LP
    def low_v(x):
        return cv2.filter2D(x, -1, lp.T, borderType=cv2.BORDER_REFLECT101)

    # choose directional lowpass
    Lr = low_h(rgb[:,:,0]).copy()
    Lg = low_h(rgb[:,:,1]).copy()
    Lb = low_h(rgb[:,:,2]).copy()

    tmp = ~use_h
    Lr[tmp] = low_v(rgb[:,:,0])[tmp]
    Lg[tmp] = low_v(rgb[:,:,1])[tmp]
    Lb[tmp] = low_v(rgb[:,:,2])[tmp]

    Hr = rgb[:,:,0] - Lr
    Hg = rgb[:,:,1] - Lg
    Hb = rgb[:,:,2] - Lb

    # replace HF of interpolated pixels
    Rf = Lr + Hg
    Bf = Lb + Hg
    Gf = Lg + 0.5*(Hr + Hb)

    # keep known sensor samples untouched
    Rf[mask_r] = raw[mask_r]
    Bf[mask_b] = raw[mask_b]
    Gf[mask_g] = raw[mask_g]

    rgb[:,:,0] = Rf
    rgb[:,:,1] = Gf
    rgb[:,:,2] = Bf

    return rgb.astype(np.float32)

# ==========================================================
# TRUE MLRI (Minimized-Laplacian Residual Interpolation)
# Strong classical demosaicing between RI and ARI
#
# Input:
#   raw_img : float32 [0..1]
#   pattern : rawpy raw_pattern
#
# Output:
#   rgb float32 [0..1]
# ==========================================================

def demosaic_true_mlri(raw_img, pattern):

    raw = raw_img.astype(np.float32)
    h, w = raw.shape

    # ------------------------------------------------------
    # CFA MAP
    # ------------------------------------------------------
    idx = np.tile(pattern, (h//2 + 1, w//2 + 1))[:h, :w]

    mask_r = (idx == 0)
    mask_b = (idx == 2)
    mask_g = (idx == 1) | (idx == 3)

    rgb = np.zeros((h,w,3), np.float32)

    rgb[:,:,0][mask_r] = raw[mask_r]
    rgb[:,:,1][mask_g] = raw[mask_g]
    rgb[:,:,2][mask_b] = raw[mask_b]

    # ======================================================
    # STEP 1 : GREEN USING MINIMIZED LAPLACIAN MODEL
    # ======================================================

    L  = np.roll(raw, 1, axis=1)
    Rr = np.roll(raw,-1, axis=1)
    U  = np.roll(raw, 1, axis=0)
    D  = np.roll(raw,-1, axis=0)

    L2 = np.roll(raw, 2, axis=1)
    R2 = np.roll(raw,-2, axis=1)
    U2 = np.roll(raw, 2, axis=0)
    D2 = np.roll(raw,-2, axis=0)

    # Laplacian corrected estimates
    Gh = (L + Rr)/2 + (2*raw - L2 - R2)/4
    Gv = (U + D )/2 + (2*raw - U2 - D2)/4

    # Minimized Laplacian costs
    lap_h = np.abs(L2 - 2*raw + R2)
    lap_v = np.abs(U2 - 2*raw + D2)

    tex_h = np.abs(L - Rr)
    tex_v = np.abs(U - D)

    ch = lap_h + 0.7 * tex_h
    cv = lap_v + 0.7 * tex_v

    ch = cv2.GaussianBlur(ch, (5,5), 0)
    cv = cv2.GaussianBlur(cv, (5,5), 0)

    wh = 1/(ch + 1e-6)
    wv = 1/(cv + 1e-6)

    G_est = (wh*Gh + wv*Gv)/(wh + wv)

    rb = mask_r | mask_b

    G = rgb[:,:,1].copy()
    G[rb] = G_est[rb]
    rgb[:,:,1] = G

    # ======================================================
    # STEP 2 : RESIDUALS
    # ======================================================

    RG = np.zeros((h,w), np.float32)
    BG = np.zeros((h,w), np.float32)

    RG[mask_r] = raw[mask_r] - G[mask_r]
    BG[mask_b] = raw[mask_b] - G[mask_b]

    # ======================================================
    # STEP 3 : MLRI RESIDUAL INTERPOLATION
    # ======================================================

    RGh = (np.roll(RG,1,1) + np.roll(RG,-1,1))/2
    RGv = (np.roll(RG,1,0) + np.roll(RG,-1,0))/2

    BGh = (np.roll(BG,1,1) + np.roll(BG,-1,1))/2
    BGv = (np.roll(BG,1,0) + np.roll(BG,-1,0))/2

    gh = np.abs(np.roll(G,1,1) - np.roll(G,-1,1))
    gv = np.abs(np.roll(G,1,0) - np.roll(G,-1,0))

    lapg_h = np.abs(np.roll(G,2,1) - 2*G + np.roll(G,-2,1))
    lapg_v = np.abs(np.roll(G,2,0) - 2*G + np.roll(G,-2,0))

    wrh = 1/(gh + lapg_h + 1e-6)
    wrv = 1/(gv + lapg_v + 1e-6)

    RGi = (wrh*RGh + wrv*RGv)/(wrh + wrv)
    BGi = (wrh*BGh + wrv*BGv)/(wrh + wrv)

    RGi = cv2.GaussianBlur(RGi, (3,3), 0)
    BGi = cv2.GaussianBlur(BGi, (3,3), 0)

    # ======================================================
    # STEP 4 : RECONSTRUCT
    # ======================================================

    R = G + RGi
    B = G + BGi

    R[mask_r] = raw[mask_r]
    B[mask_b] = raw[mask_b]

    rgb[:,:,0] = R
    rgb[:,:,2] = B

    # ======================================================
    # STEP 5 : DETAIL REFINE
    # ======================================================

    hp = G - cv2.GaussianBlur(G, (3,3), 0)

    rgb[:,:,0] += 0.18 * hp
    rgb[:,:,2] += 0.18 * hp

    rgb[:,:,0][mask_r] = raw[mask_r]
    rgb[:,:,2][mask_b] = raw[mask_b]

    return rgb.astype(np.float32)


def demosaic_true_ari(raw_img, pattern, iterations=4):

    raw = raw_img.astype(np.float32)
    h, w = raw.shape

    idx = np.tile(pattern, (h//2 + 1, w//2 + 1))[:h, :w]

    mask_r = (idx == 0)
    mask_b = (idx == 2)
    mask_g = (idx == 1) | (idx == 3)
    rb = mask_r | mask_b

    rgb = np.zeros((h, w, 3), np.float32)

    rgb[:,:,0][mask_r] = raw[mask_r]
    rgb[:,:,1][mask_g] = raw[mask_g]
    rgb[:,:,2][mask_b] = raw[mask_b]

    # ------------------------------------------------------
    # GOOD INITIAL GREEN ESTIMATE
    # ------------------------------------------------------
    G = raw.copy()

    Gh0 = (
        np.roll(raw,1,1) + np.roll(raw,-1,1) +
        np.roll(raw,1,0) + np.roll(raw,-1,0)
    ) * 0.25

    G[rb] = Gh0[rb]

    # ------------------------------------------------------
    # ITERATIVE GREEN REFINEMENT
    # ------------------------------------------------------
    for _ in range(iterations):

        L  = np.roll(G, 1, 1)
        Rr = np.roll(G,-1, 1)
        U  = np.roll(G, 1, 0)
        D  = np.roll(G,-1, 0)

        L2 = np.roll(G, 2, 1)
        R2 = np.roll(G,-2, 1)
        U2 = np.roll(G, 2, 0)
        D2 = np.roll(G,-2, 0)

        Gh_ri = (L + Rr) * 0.5
        Gv_ri = (U + D ) * 0.5

        Gh_ml = Gh_ri + (2*G - L2 - R2) * 0.25
        Gv_ml = Gv_ri + (2*G - U2 - D2) * 0.25

        ch1 = np.abs(L - Rr)
        cv1 = np.abs(U - D)

        ch2 = ch1 + np.abs(2*G - L2 - R2)
        cv2m = cv1 + np.abs(2*G - U2 - D2)

        ch1 = cv2.GaussianBlur(ch1,(5,5),0)
        cv1 = cv2.GaussianBlur(cv1,(5,5),0)
        ch2 = cv2.GaussianBlur(ch2,(5,5),0)
        cv2m = cv2.GaussianBlur(cv2m,(5,5),0)

        eps = 1e-6

        w1h = 1/(ch1+eps)
        w1v = 1/(cv1+eps)
        w2h = 1/(ch2+eps)
        w2v = 1/(cv2m+eps)

        Gnew = (
            w1h*Gh_ri + w1v*Gv_ri +
            w2h*Gh_ml + w2v*Gv_ml
        ) / (w1h+w1v+w2h+w2v+eps)

        G[rb] = 0.65*G[rb] + 0.35*Gnew[rb]

    G[mask_g] = raw[mask_g]
    rgb[:,:,1] = G

    # ------------------------------------------------------
    # RESIDUALS
    # ------------------------------------------------------
    RG = np.zeros((h,w), np.float32)
    BG = np.zeros((h,w), np.float32)

    RG[mask_r] = raw[mask_r] - G[mask_r]
    BG[mask_b] = raw[mask_b] - G[mask_b]

    for _ in range(iterations):

        RGh = (np.roll(RG,1,1)+np.roll(RG,-1,1))*0.5
        RGv = (np.roll(RG,1,0)+np.roll(RG,-1,0))*0.5

        BGh = (np.roll(BG,1,1)+np.roll(BG,-1,1))*0.5
        BGv = (np.roll(BG,1,0)+np.roll(BG,-1,0))*0.5

        gh = np.abs(np.roll(G,1,1)-np.roll(G,-1,1))
        gv = np.abs(np.roll(G,1,0)-np.roll(G,-1,0))

        gh = cv2.GaussianBlur(gh,(3,3),0)
        gv = cv2.GaussianBlur(gv,(3,3),0)

        wh = 1/(gh+1e-6)
        wv = 1/(gv+1e-6)

        RGi = (wh*RGh + wv*RGv)/(wh+wv+1e-6)
        BGi = (wh*BGh + wv*BGv)/(wh+wv+1e-6)

        RG[~mask_r] = 0.7*RG[~mask_r] + 0.3*RGi[~mask_r]
        BG[~mask_b] = 0.7*BG[~mask_b] + 0.3*BGi[~mask_b]

    R = G + RG
    B = G + BG

    R[mask_r] = raw[mask_r]
    B[mask_b] = raw[mask_b]

    rgb[:,:,0] = R
    rgb[:,:,2] = B

    # ------------------------------------------------------
    # DETAIL REFINE
    # ------------------------------------------------------
    Glp = cv2.GaussianBlur(G,(3,3),0)
    Ghp = G - Glp

    rgb[:,:,0] += 0.22 * Ghp
    rgb[:,:,2] += 0.22 * Ghp

    rgb[:,:,0][mask_r] = raw[mask_r]
    rgb[:,:,2][mask_b] = raw[mask_b]

    return rgb.astype(np.float32)

# ==========================================================
# LOAD TRAINED CNN MODEL INTO CURRENT ISP NOTEBOOK
# OPTIMIZED VERSION (AUTO CPU / CUDA)
# Efficient RAM + CPU + GPU usage
# ==========================================================
# ----------------------------------------------------------
# DEVICE AUTO SELECT
# ----------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# Use all CPU threads when on CPU
torch.set_num_threads(os.cpu_count())

print("Using device:", device)


# ----------------------------------------------------------
# SAME MODEL USED DURING TRAINING
# ----------------------------------------------------------
class TinyDemosaicNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.up = nn.Sequential(
            nn.ConvTranspose2d(4, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )

        self.body = nn.Sequential(
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64,64,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64,64,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64,32,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32,3,3,padding=1), nn.Sigmoid()
        )

    def forward(self, x):
        x = self.up(x)
        x = self.body(x)
        return x


# ----------------------------------------------------------
# LOAD MODEL SAFELY
# ----------------------------------------------------------
gc.collect()

if device == "cuda":
    torch.cuda.empty_cache()

cnn_model = TinyDemosaicNet()

# load on CPU first (safer memory behavior)
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_cnn_demosaic.pth")
state = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)
cnn_model.load_state_dict(state)

cnn_model = cnn_model.to(device)
cnn_model.eval()

# inference optimizations
for p in cnn_model.parameters():
    p.requires_grad = False

print("CNN model loaded on", device)


# ----------------------------------------------------------
# PACK RAW TO 4 CHANNELS
# Any Bayer Pattern
# ----------------------------------------------------------
def pack_raw_to_4ch(raw_img, pattern):

    h, w = raw_img.shape

    h2 = h // 2
    w2 = w // 2

    idx = np.tile(pattern, (h//2 + 1, w//2 + 1))[:h, :w]

    out = np.empty((h2, w2, 4), dtype=np.float32)

    for c in range(4):
        vals = raw_img[idx == c]
        out[:, :, c] = vals.reshape(h2, w2)

    return out


# ----------------------------------------------------------
# CNN DEMOSAIC
# Auto full image on CPU
# Auto tiled on GPU (avoids OOM)
# ----------------------------------------------------------
@torch.no_grad()
def demosaic_cnn(raw_img, pattern, tile=384, overlap=32):

    x_np = pack_raw_to_4ch(raw_img, pattern)

    # ------------------------------------------------------
    # CPU MODE = full image direct
    # ------------------------------------------------------
    if device == "cpu":

        x = torch.from_numpy(x_np)\
                .permute(2,0,1)\
                .unsqueeze(0)\
                .float()

        pred = cnn_model(x)[0].permute(1,2,0).numpy()

        return pred.astype(np.float32, copy=False)

    # ------------------------------------------------------
    # CUDA MODE = tiled inference
    # ------------------------------------------------------
    H, W, _ = x_np.shape

    out = np.zeros((H*2, W*2, 3), dtype=np.float32)
    weight = np.zeros((H*2, W*2, 3), dtype=np.float32)

    step = tile - overlap

    for y in range(0, H, step):
        for x0 in range(0, W, step):

            y1 = min(y + tile, H)
            x1 = min(x0 + tile, W)

            patch = x_np[y:y1, x0:x1]

            inp = torch.from_numpy(patch)\
                    .permute(2,0,1)\
                    .unsqueeze(0)\
                    .float()\
                    .to(device)

            pred = cnn_model(inp)[0].permute(1,2,0).cpu().numpy()

            oy0 = y * 2
            ox0 = x0 * 2
            oy1 = oy0 + pred.shape[0]
            ox1 = ox0 + pred.shape[1]

            out[oy0:oy1, ox0:ox1] += pred
            weight[oy0:oy1, ox0:ox1] += 1.0

            del inp, pred

        if device == "cuda":
            torch.cuda.empty_cache()

    out /= np.maximum(weight, 1e-8)

    return out.astype(np.float32)

__all__ = [
    "demosaic_nearest",
    "demosaic_true_mhc_v2",
    "demosaic_true_hamilton",
    "demosaic_lmmse_true",
    "demosaic_dlmmse_true",
    "demosaic_true_mlri",
    "demosaic_true_ari",
    "demosaic_menon_true",
    "demosaic_cnn"
]