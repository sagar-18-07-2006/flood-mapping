import numpy as np
from src.flood_detection import detect_change
from src.pipeline import summarize_result

def test_detects_strong_backscatter_drop():
    before = np.full((20, 20), -10.0, dtype=float)
    after = before.copy()
    after[5:15, 5:15] -= 5.0

    mask, change = detect_change(
        before, after, threshold_db=-2.0, min_pixels=5
    )

    assert mask.sum() > 0
    assert change[10, 10] <= -5.0


def test_summarizes_flood_mask_result():
    mask = np.zeros((100, 100), dtype="uint8")
    mask[:10, :] = 1

    candidate_pixels, coverage, level = summarize_result(mask)

    assert candidate_pixels == 1000
    assert coverage == 10
    assert level == "HIGH FLOOD-CANDIDATE AREA"
