from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from reassess_v13_3_13_accessory_architecture import (
    bounded_crop,crop_to_source,scale_parameters,source_to_crop
)
from run_v13_3_13_multi_image_pilot import geometry


def test_coordinate_round_trip_in_valid_translation_crop():
    native=np.zeros((900,600),bool)
    native[301,209]=True
    translated=geometry(native,"translation")
    y,x=np.argwhere(translated)[0]
    valid=geometry(np.ones_like(native),"translation")
    crop=bounded_crop((0,0,370,450),valid)
    point=[[x,y]]
    local=source_to_crop(point,crop)
    assert (local>=0).all()
    assert np.array_equal(crop_to_source(local,crop),point)
    dy,dx=np.argwhere(valid)[0]
    assert (x-dx,y-dy)==(209,301)
    assert not translated[~valid].any()


def test_resize_has_shared_frame_and_proposal_radii_scale_with_source():
    native=np.zeros((1024,800),bool)
    native[144:220,232:316]=True
    resized=geometry(native,"resize")
    assert resized.shape==(768,600) and int(resized.sum())==57*63
    before=scale_parameters(native.shape)
    after=scale_parameters(resized.shape)
    for name in ("group_dilation_px","hair_search_px"):
        assert after[name]/before[name]==.75
    assert after["seed_area_min"]/before["seed_area_min"]==.75**2


def test_crop_shift_round_trip_preserves_samples_and_excludes_padding():
    native=np.arange(1024)[:,None].repeat(800,axis=1)
    shifted=geometry(native,"crop-shift")
    valid=geometry(np.ones_like(native,bool),"crop-shift")
    assert np.array_equal(shifted[valid],native[30:].ravel())
    assert not shifted[~valid].any()


def test_native_small_image_quantization_is_exposed():
    native=np.zeros((597,335),bool)
    resized=geometry(native,"resize")
    assert resized.shape==(448,251)
    assert scale_parameters(native.shape)["scale"]==3
    assert scale_parameters(resized.shape)["scale"]==3
