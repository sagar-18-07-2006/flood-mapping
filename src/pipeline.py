import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import CONFIG, ROOT
from .io_utils import read_raster, write_raster, demo_profile
from .flood_detection import detect_change, apply_terrain_filter

def summarize_result(mask):
    candidate_pixels = int(mask.sum())
    coverage = 100 * candidate_pixels / mask.size

    if coverage >= 10:
        level = "HIGH FLOOD-CANDIDATE AREA"
    elif coverage >= 2:
        level = "MODERATE FLOOD-CANDIDATE AREA"
    elif candidate_pixels > 0:
        level = "LOW FLOOD-CANDIDATE AREA"
    else:
        level = "NO SIGNIFICANT FLOOD CANDIDATES"

    return candidate_pixels, coverage, level


def save_preview(mask, change, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].imshow(change, cmap="RdBu_r")
    axes[0].set_title("SAR backscatter change (dB)")
    axes[0].axis("off")
    colorbar = fig.colorbar(axes[0].images[0], ax=axes[0], fraction=0.046)
    colorbar.set_label("dB")

    axes[1].imshow(mask, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Flood candidate mask")
    axes[1].axis("off")
    fig.colorbar(axes[1].images[0], ax=axes[1], fraction=0.046).set_ticks([0, 1])
    fig.tight_layout()

    preview_path = out_dir / "demo_flood_preview.png"
    fig.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return preview_path


def run_demo(drop_db=-6.0, seed=42):
    out_dir = ROOT / CONFIG["paths"]["outputs"]
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    h, w = 300, 300

    before = -12 + rng.normal(0, 1.5, (h, w)).astype("float32")
    after = before.copy()

    yy, xx = np.ogrid[:h, :w]
    flood_region = (
        ((xx - 165) ** 2 / 55**2) +
        ((yy - 155) ** 2 / 75**2)
    ) < 1
    after[flood_region] -= abs(drop_db)

    mask, change = detect_change(
        before,
        after,
        threshold_db=CONFIG["processing"]["flood_threshold_db"],
        min_pixels=CONFIG["processing"]["min_connected_pixels"],
    )

    slope = 2 + 3 * (yy / h) + np.zeros((h, w))
    final_mask = apply_terrain_filter(
        mask,
        slope,
        CONFIG["processing"]["max_slope_degrees"],
    )

    profile = demo_profile(w, h)
    write_raster(
        out_dir / "demo_sar_change_db.tif",
        change,
        profile,
        dtype="float32",
        nodata=-9999,
    )
    write_raster(
        out_dir / "demo_flood_mask.tif",
        final_mask,
        {**profile, "dtype": "uint8"},
        dtype="uint8",
        nodata=0,
    )

    candidate_pixels, coverage, level = summarize_result(final_mask)
    preview_path = save_preview(final_mask, change, out_dir)

    print("Synthetic flood assessment")
    print(f"Result: {level}")
    print(f"Flood-candidate pixels: {candidate_pixels:,}")
    print(f"Candidate coverage: {coverage:.2f}%")
    print("Note: prototype result based on synthetic SAR backscatter; not an operational flood warning.")
    print(f"Outputs: {out_dir}")
    print(f"Preview: {preview_path}")


def run_rasters(before_path, after_path, slope_path=None):
    before, profile, _, _, _ = read_raster(before_path)
    after, _, _, _, _ = read_raster(after_path)
    if before.shape != after.shape:
        raise ValueError("Before and after rasters must have the same dimensions.")

    if slope_path:
        slope, _, _, _, _ = read_raster(slope_path)
        if slope.shape != before.shape:
            raise ValueError("Slope raster must match the before/after raster dimensions.")
    else:
        slope = np.zeros(before.shape, dtype="float32")

    mask, change = detect_change(
        before,
        after,
        threshold_db=CONFIG["processing"]["flood_threshold_db"],
        min_pixels=CONFIG["processing"]["min_connected_pixels"],
    )
    final_mask = apply_terrain_filter(
        mask,
        slope,
        CONFIG["processing"]["max_slope_degrees"],
    )

    out_dir = ROOT / CONFIG["paths"]["outputs"]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_raster(
        out_dir / "custom_sar_change_db.tif",
        change,
        {**profile, "dtype": "float32"},
        dtype="float32",
        nodata=-9999,
    )
    write_raster(
        out_dir / "custom_flood_mask.tif",
        final_mask,
        {**profile, "dtype": "uint8"},
        dtype="uint8",
        nodata=0,
    )

    candidate_pixels, coverage, level = summarize_result(final_mask)
    preview_path = save_preview(final_mask, change, out_dir)
    print("Flood assessment")
    print(f"Result: {level}")
    print(f"Flood-candidate pixels: {candidate_pixels:,}")
    print(f"Candidate coverage: {coverage:.2f}%")
    print("Note: baseline SAR change detector; validate with rainfall, DEM, and ground observations.")
    print(f"Preview: {preview_path}")

def main():
    parser = argparse.ArgumentParser(description="Bengaluru Flood Mapping pipeline")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--drop-db", type=float, default=-6.0,
                        help="Synthetic SAR backscatter drop in dB (for --demo)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the synthetic demo")
    parser.add_argument("--before", type=Path,
                        help="Before-flood SAR raster in dB")
    parser.add_argument("--after", type=Path,
                        help="After-flood SAR raster in dB")
    parser.add_argument("--slope", type=Path,
                        help="Optional slope raster in degrees")
    args = parser.parse_args()

    if args.before or args.after:
        if not args.before or not args.after:
            parser.error("--before and --after must be provided together")
        run_rasters(args.before, args.after, args.slope)
    elif args.demo:
        run_demo(drop_db=args.drop_db, seed=args.seed)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
