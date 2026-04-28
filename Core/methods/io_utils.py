import os
import cv2
import rawpy
import numpy as np
import matplotlib.pyplot as plt
import time

# ---------------------------------------------------
# RAWPY REFERENCE IMAGE
# ---------------------------------------------------
def rawpy_ref(path):
    with rawpy.imread(path) as raw:
        img = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=8
        )
    return img


# ---------------------------------------------------
# PHONE JPG PAIR LOADER
# ---------------------------------------------------
def load_phone_jpg(raw_path, jpg_folder=None):

    if "phone_raw" not in raw_path.replace("\\", "/"):
        return None

    name = os.path.splitext(os.path.basename(raw_path))[0]

    exts = [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]

    # ----------------------------------
    # AUTO PATH RESOLVE (BEST)
    # ----------------------------------
    if jpg_folder is None:
        BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        jpg_folder = os.path.join(BASE, "data", "phone_jpg")

    for e in exts:
        p = os.path.join(jpg_folder, name + e)

        if os.path.exists(p):
            #print("FOUND JPG:", p)   # debug
            img = cv2.imread(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img

    print("NOT FOUND JPG for:", name)  # debug
    return None


# ---------------------------------------------------
# LOAD REFERENCES
# ---------------------------------------------------
def load_reference_batch(files, show=True, use_jpg=True):

    refs = []
    jpgs = []

    for f in files:
        try:
            refs.append(rawpy_ref(f))
        except Exception as e:
            print("❌ RAWPY FAILED:", f)
            print(e)
            refs.append(None)

        if use_jpg:
            jpgs.append(load_phone_jpg(f))
        else:
            jpgs.append(None)

    if show:

        n = len(files)
        rows = 2 if use_jpg else 1

        fig, ax = plt.subplots(rows, n, figsize=(6*n, 5*rows))

        # force ax to always be 2D
        if rows == 1:
            ax = np.expand_dims(ax, axis=0)

        if n == 1:
            ax = np.array(ax).reshape(rows,1)

        for i in range(n):

            # RAWPY
            if refs[i] is not None:
                ax[0,i].imshow(refs[i])
                ax[0,i].set_title(f"RawPy {i+1}")
            else:
                ax[0,i].text(0.5,0.5,"Failed", ha="center")

            ax[0,i].axis("off")

            # JPG only if enabled
            if use_jpg and rows == 2:
                if jpgs[i] is not None:
                    ax[1,i].imshow(jpgs[i])
                    ax[1,i].set_title(f"JPG {i+1}")
                else:
                    ax[1,i].text(0.5,0.5,"No JPG", ha="center")

                ax[1,i].axis("off")

        plt.tight_layout()
        plt.show()

    return refs, jpgs

def load_linear_raw(path):

    with rawpy.imread(path) as raw:

        raw_img = raw.raw_image.copy().astype(np.float32)

        black = np.array(raw.black_level_per_channel, dtype=np.float32)
        white = float(raw.white_level)

        pattern = raw.raw_pattern.copy()
        wb = np.array(raw.camera_whitebalance, dtype=np.float32)
        desc = raw.color_desc

        h, w = raw_img.shape

        idx_map = np.tile(pattern, (h//2+1, w//2+1))[:h,:w]

        black_map = black[idx_map]

        linear = raw_img - black_map
        linear = np.clip(linear, 0, None)

        denom = max((white - black.max()), 1.0)

        linear = linear / denom

        linear_disp = np.clip(linear, 0, 1)

        bit_depth = int(np.ceil(np.log2(white + 1)))
        sat_pct = float((raw_img >= white).mean() * 100.0)

    return {
        "path": path,
        "raw": raw_img,
        "linear": linear,
        "linear_disp": linear_disp,
        "pattern": pattern,
        "idx_map": idx_map,
        "wb": wb,
        "desc": desc,
        "black": black,
        "black_map": black_map,
        "white": white,
        "usable_range": denom,
        "bit_depth": bit_depth,
        "sat_pct": sat_pct,
        "shape": (h,w)
    }


def load_raw_batch(files, debug=False):

    t0 = time.time()

    raw_sets = [load_linear_raw(f) for f in files]

    if debug:

        print("Load time:", round(time.time()-t0,2), "sec")
        print("Loaded:", len(raw_sets), "RAW files")

        for k, d in enumerate(raw_sets):

            print(f"\nIMG {k+1}")
            print("Path:", d["path"])
            print("Shape:", d["shape"])
            print("Pattern:\n", d["pattern"])
            print("WB:", d["wb"])
            print("Black:", d["black"])
            print("White:", d["white"])
            print("Bit depth:", d["bit_depth"])
            print("Saturated %:", round(d["sat_pct"],4))
            print("Linear min/max:", d["linear"].min(), d["linear"].max())

    return raw_sets