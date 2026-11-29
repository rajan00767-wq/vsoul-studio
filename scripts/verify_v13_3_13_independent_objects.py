"""Experimental verification against independently supplied source expectations."""
import numpy as np


def verify_objects(source, candidate, source_weight, valid, parts, garment, *, min_coverage=.90):
    """Assess per-part appearance and garment transfer in the shared valid domain.

    The caller supplies source reference masks independently of the prediction.
    None means unverified source expectations. An empty mapping means that a
    reference explicitly confirms that there are no source accessories.
    """
    if parts is None or garment is None:
        return {"status": "UNVERIFIED", "reason": "Independent source expectations unavailable"}
    rgb_difference = np.abs(candidate.astype(np.int16)-source.astype(np.int16)).mean(axis=2)
    source_retained = valid & (source_weight >= .5) & (rgb_difference < 40)
    covered = {}
    expected = np.zeros_like(valid)
    for name, part in parts.items():
        region = valid & part
        expected |= region
        area = int(region.sum())
        ratio = float((region & source_retained).sum() / area) if area else None
        covered[name] = {"sampled_px":area, "coverage":ratio, "status":
                         "UNSAMPLED" if ratio is None else "PASS" if ratio >= min_coverage else "FAIL"}
    garment_transfer = source_retained & garment & ~expected
    return {"status":"FAIL" if garment_transfer.any() or any(
                part["status"]=="FAIL" for part in covered.values()) else "PASS" if valid.any() else "UNVERIFIED",
            "parts":covered, "unexpected_source_garment_px":int(garment_transfer.sum()),
            "min_coverage":min_coverage, "rgb_difference_limit":40, "source_weight_min":.5}
