import numpy as np
import pytest

from scripts.verify_v13_3_13_independent_objects import verify_objects


@pytest.mark.parametrize("scenario, expected", [
    ("missing_tail","FAIL"), ("partial_bow","FAIL"), ("extra_garment","FAIL"),
    ("multiple_bows","PASS"), ("missing_second_bow","FAIL"), ("no_bow","PASS"),
    ("checked_bow","PASS"), ("checked_garment","FAIL"), ("unverified","UNVERIFIED"),
])
def test_independent_photographic_objects(scenario, expected):
    y,x = np.indices((64,64))
    loop = (x >= 7) & (x < 24) & (y >= 10) & (y < 19)
    tail = (x >= 14) & (x < 18) & (y >= 19) & (y < 31)
    second = (x >= 41) & (x < 55) & (y >= 20) & (y < 28)
    dress = y >= 36
    parts = {"left_loop":loop, "left_tail":tail}
    source = np.full((64,64,3),211,np.uint8)
    source[loop | tail | second] = (130,65,88)
    source[dress] = (106,76,90)
    candidate = np.full_like(source, (38,47,69))
    retained = loop | tail
    if scenario == "missing_tail":
        retained &= ~tail
    elif scenario == "partial_bow":
        retained &= ~(loop & (x < 13))
    elif scenario == "extra_garment":
        retained |= dress & (x > 44)
    elif scenario in ("multiple_bows","missing_second_bow"):
        parts["right_bow"] = second
        if scenario == "multiple_bows":
            retained |= second
    elif scenario in ("no_bow","checked_garment"):
        parts = {}
        retained[:] = False
        if scenario == "checked_garment":
            retained |= dress & (x < 29)
    if scenario in ("checked_bow","checked_garment"):
        checks = (x//3+y//3)%2 == 0
        source[checks & (loop | tail | dress)] = (156,160,161)
    candidate[retained] = source[retained]
    result = verify_objects(source,candidate,retained.astype(float),np.ones_like(loop),
                            None if scenario=="unverified" else parts,dress)
    assert result["status"] == expected
    if scenario in ("extra_garment","checked_garment"):
        assert result["unexpected_source_garment_px"] > 0
