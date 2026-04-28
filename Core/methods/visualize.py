import numpy as np
import matplotlib.pyplot as plt
import cv2
import os


# ---------------------------------------------------
# SINGLE BAYER VISUALIZATION
# ---------------------------------------------------
def show_bayer(linear, pattern, title="RAW", figsize=(8,6)):

    h, w = linear.shape

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    idx_map = np.tile(pattern, (h//2 + 1, w//2 + 1))[:h, :w]

    rgb[:,:,0][idx_map == 0] = linear[idx_map == 0]
    rgb[:,:,1][(idx_map == 1) | (idx_map == 3)] = linear[(idx_map == 1) | (idx_map == 3)]
    rgb[:,:,2][idx_map == 2] = linear[idx_map == 2]

    rgb /= (rgb.max() + 1e-8)

    plt.figure(figsize=figsize)
    plt.imshow(rgb)
    plt.title(title)
    plt.axis("off")
    plt.show()


# ---------------------------------------------------
# BATCH BAYER VISUALIZATION
# ---------------------------------------------------
def show_bayer_batch(raw_sets):

    for i, d in enumerate(raw_sets):

        show_bayer(
            d["linear"],
            d["pattern"],
            title=f"IMG {i+1} Bayer Visualization"
        )


# ---------------------------------------------------
# SIMPLE COPY PREP SETS
# ---------------------------------------------------
def make_prep_sets(lsc_sets):

    return [x.copy() for x in lsc_sets]


# ---------------------------------------------------
# INTERNAL : RAW BAYER TO RGB VISUALIZER
# ---------------------------------------------------
def bayer_to_rgb_preview(img, pattern):

    h, w = img.shape

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    idx = np.tile(
        pattern,
        (h//2 + 1, w//2 + 1)
    )[:h, :w]

    rgb[:,:,0][idx == 0] = img[idx == 0]

    rgb[:,:,1][(idx == 1) | (idx == 3)] = \
        img[(idx == 1) | (idx == 3)]

    rgb[:,:,2][idx == 2] = img[idx == 2]

    rgb /= (rgb.max() + 1e-8)

    return rgb


# ---------------------------------------------------
# SHOW PREPROCESSING STAGES
# ---------------------------------------------------
def show_preprocessing_stages(
    raw_sets,
    dpc_sets,
    prep_sets,
    show=True,
    debug=False
):

    n = len(raw_sets)

    if show:

        fig, ax = plt.subplots(
            n,
            3,
            figsize=(15,5*n)
        )

        if n == 1:
            ax = np.array(ax).reshape(1,3)

    for i in range(n):

        imgs = [
            raw_sets[i]["linear"],
            dpc_sets[i],
            prep_sets[i]
        ]

        titles = [
            "Linear RAW",
            "After DPC",
            "After DPC + LSC"
        ]

        if show:

            for j in range(3):

                rgb = bayer_to_rgb_preview(
                    imgs[j],
                    raw_sets[i]["pattern"]
                )

                ax[i,j].imshow(rgb)
                ax[i,j].set_title(
                    f"IMG {i+1} {titles[j]}"
                )
                ax[i,j].axis("off")

        if debug:

            print(f"IMG {i+1}")
            print(
                "Linear :",
                raw_sets[i]["linear"].min(),
                raw_sets[i]["linear"].max(),
                raw_sets[i]["linear"].mean()
            )

            print(
                "DPC    :",
                dpc_sets[i].min(),
                dpc_sets[i].max(),
                dpc_sets[i].mean()
            )

            print(
                "PREP   :",
                prep_sets[i].min(),
                prep_sets[i].max(),
                prep_sets[i].mean()
            )

            print("-"*50)

    if show:
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------
# INTERNAL JPG LOADER
# ---------------------------------------------------
def _load_phone_jpg(raw_path):

    if "phone_raw" not in raw_path.replace("\\", "/"):
        return None

    name = os.path.splitext(
        os.path.basename(raw_path)
    )[0]

    exts = [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]

    # Core/methods/visualize.py -> go up to Project/Core
    BASE = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    jpg_folder = os.path.join(
        BASE,
        "data",
        "phone_jpg"
    )

    for e in exts:

        p = os.path.join(
            jpg_folder,
            name + e
        )

        if os.path.exists(p):

            img = cv2.imread(p)
            img = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            return img.astype(np.float32) / 255.0

    return None


# ---------------------------------------------------
# FINAL COMPARISON VIEWER
# ---------------------------------------------------
def show_final_compare(
    render_sets,
    files,
    refs=None,
    use_rawpy=True,
    use_phone_jpg=True,
    figsize_scale=6
):

    n = len(render_sets)

    cols = 1
    if use_rawpy:
        cols += 1
    if use_phone_jpg:
        cols += 1

    fig, ax = plt.subplots(
        n,
        cols,
        figsize=(figsize_scale*cols, figsize_scale*n)
    )

    if n == 1:
        ax = np.array(ax).reshape(1, cols)

    for i in range(n):

        c = 0

        # -----------------------------------
        # OUR RESULT
        # -----------------------------------
        our = np.clip(render_sets[i], 0, 1)

        ax[i,c].imshow(our)
        ax[i,c].set_title(
            f"IMG {i+1} - Our Pipeline"
        )
        ax[i,c].axis("off")

        c += 1

        # -----------------------------------
        # RAWPY
        # -----------------------------------
        if use_rawpy:

            if refs is not None:

                ref = refs[i].astype(np.float32)

                if ref.max() > 1.5:
                    ref = ref / 255.0

                ref = np.clip(ref, 0, 1)

                ax[i,c].imshow(ref)
                ax[i,c].set_title(
                    f"IMG {i+1} - RawPy"
                )

            else:
                ax[i,c].text(
                    0.5, 0.5,
                    "No Ref",
                    ha="center",
                    va="center"
                )

            ax[i,c].axis("off")
            c += 1

        # -----------------------------------
        # PHONE JPG
        # -----------------------------------
        if use_phone_jpg:

            jpg = _load_phone_jpg(files[i])

            if jpg is not None:

                ax[i,c].imshow(jpg)
                ax[i,c].set_title(
                    f"IMG {i+1} - Phone JPG"
                )

            else:
                ax[i,c].text(
                    0.5, 0.5,
                    "No JPG",
                    ha="center",
                    va="center"
                )

            ax[i,c].axis("off")

    plt.tight_layout()
    plt.show()