"""Add an elevation-band legend to the study-area map (fig01).

The elevation-band background of reports/figures/uib_zones_map.png is a live GEE
SRTM thumbnail produced by gee/01_build_zones.py, which a reporting-only pass must
not re-run. This script therefore reuses that committed raster as-is and composites
an elevation-band colour legend into the empty lower-left of the map, keeping
3.5 in / 300 dpi. No GEE, no model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
_FIG = _REPO / "reports" / "figures" / "uib_zones_map.png"
# pristine GEE raster cached once so re-runs never composite onto a composite
_BASE = _REPO / "data" / "interim" / "uib_zones_map_base.png"

# band palette + edges from gee/01_build_zones.py (_BAND_PALETTE) and config.yaml
_BAND_PALETTE = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]
_BAND_LABELS = ["B1 <3000 m", "B2 3000-4000 m", "B3 4000-5000 m",
                "B4 5000-6000 m", "B5 >6000 m"]


def main() -> None:
    import shutil
    if not _BASE.exists():                      # cache the pristine GEE raster once
        _BASE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(_FIG, _BASE)
    img = np.asarray(Image.open(_BASE).convert("RGB"))
    # crop the baked-in title strip at the top (IEEE: the caption carries the title)
    img = img[int(round(0.115 * img.shape[0])):, :, :]
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(3.5, 3.5 * h / w), dpi=300)
    ax.imshow(img)
    ax.axis("off")

    # elevation-band legend, placed in the empty lower-left corner of the map
    handles = [Patch(facecolor=c, edgecolor="0.3", lw=0.3, label=lab)
               for c, lab in zip(_BAND_PALETTE, _BAND_LABELS)]
    ax.legend(handles=handles, title="Elevation band", loc="lower left",
              fontsize=5.0, title_fontsize=5.5, frameon=True, framealpha=0.85,
              borderpad=0.4, handlelength=1.1, handleheight=1.0, labelspacing=0.3)

    fig.tight_layout(pad=0.2)
    fig.savefig(_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("composited elevation-band legend onto uib_zones_map.png")


if __name__ == "__main__":
    main()
