"""Model-free tests for supported RGB unmixing and frozen validity domains."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from finalize_v13_3_13_pa04 import unmix_supported_hair
from stabilize_v13_3_13_p2 import Ownership
from run_v13_3_13_transformation_suite import apply_transform


class FinalAnatomyTests(unittest.TestCase):
    def test_unmix_requires_observed_translucent_hair_and_preserves_accessory(self):
        shape=(64,64)
        hair=np.zeros(shape,bool)
        hair[16:48,16:48]=True
        matte=np.zeros(shape,np.uint8)
        matte[hair]=255
        matte[16,16:48]=128
        accessory=np.zeros(shape,bool)
        accessory[16,24]=True
        source=np.full((*shape,3),240,np.uint8)
        source[hair]=60
        source[16,16:48]=150
        blank=np.zeros_like(hair)
        cache=dict(source=source,source_rgb=source.copy(),matte=matte,face=blank,
                   head_neck=blank,garment_alpha=np.zeros_like(matte),
                   schp=np.where(hair,2,0),bisenet=np.where(hair,17,0))
        ownership=Ownership(hair,accessory,blank,blank,blank)
        corrected,changed,_,_=unmix_supported_hair(cache,ownership)
        self.assertTrue(changed[16,22])
        self.assertLess(abs(int(corrected[16,22,0])-60),3)
        self.assertFalse(changed[16,24])
        self.assertFalse(changed[0,0])
        self.assertFalse(changed[24,24])
        self.assertEqual(cache["matte"][16,22],128)

    def test_fill_domain_stays_outside_original_sampling(self):
        rgb=np.zeros((1024,800,3),np.uint8)
        for name,params,pixels in (("crop_shift",{"shift_up":30},994*800),
                                   ("trans_25x_20y",{"dx":25,"dy":20},1004*775)):
            moved,valid=apply_transform(rgb,name,params,(211,211,211))
            self.assertEqual(int(valid.sum()),pixels)
            self.assertTrue((moved[~valid]==211).all())
