from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from benchmark_v13_3_13_instance_discovery import branch_recovery,core_components
from reassess_v13_3_13_accessory_architecture import lift


def test_connected_support_splits_narrow_bridge_and_retains_branch():
    support=np.zeros((80,90),bool)
    support[12:32,12:30]=True
    support[12:32,49:69]=True
    support[20,30:49]=True
    support[32:47,18:20]=True
    instances=[lift(mask,roi,support.shape) for roi,mask in core_components(support)]
    assert len(instances)==2
    assert all(not (mask&~support).any() for mask in instances)
    assert not (instances[0]&instances[1]).any()
    assert sum(int(mask[35:43,18:20].sum()) for mask in instances)==16
    assert not any(mask[24,20] and mask[24,55] for mask in instances)


def sample():
    seed=np.zeros((80,80),bool)
    seed[20:32,30:41]=True
    thin=np.zeros_like(seed)
    thin[32:52,34:37]=True
    image=np.full((80,80,3),20,dtype=float)
    image[seed|thin]=[75,100,115]
    cues=dict(lab=image,valid=np.ones_like(seed),cloth=np.zeros_like(seed),
              hair=np.zeros_like(seed),face=np.zeros_like(seed))
    return seed,thin,cues


def test_recovery_is_seed_connected_and_bounded():
    seed,thin,cues=sample()
    cues["lab"][33:52,54:57]=[75,100,115]
    result=branch_recovery(seed,cues,2)
    assert (result&thin).any()
    assert not result[33:52,54:57].any()
    assert not result[44:].any()
    assert (result&seed).sum()==seed.sum()


@pytest.mark.parametrize("negative,barrier",[
    ("hair strand","hair"),("garment seam","cloth"),("checked pattern","cloth"),
    ("skin boundary","face"),("background object","valid"),
])
def test_independent_negative_barriers(negative,barrier):
    seed,thin,cues=sample()
    if barrier=="valid":
        cues[barrier][thin]=False
    else:
        cues[barrier]|=thin
    assert not (branch_recovery(seed,cues,2)&thin).any(),negative


def test_colour_only_does_not_expand_seed():
    seed,_,cues=sample()
    cues["lab"][:]=[75,100,115]
    assert np.array_equal(branch_recovery(seed,cues,2),seed)
