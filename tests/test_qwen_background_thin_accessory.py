"""The halo cleanup must not delete thin accessories.

Q02 lost its viewer-right hair bow: erosion classed 88% of a 67px-wide
organza ribbon as "outer contour", and the halo line then zeroed it because
its distance to the pale backdrop (median 104) sat under the 120 cutoff. The
left bow, 174px and solid, survived erosion and never reached that line.

Morphology cannot tell the two apart -- opening a thin strip returns most of
it to the contour band -- so the cutoff carries the separation instead, at
twice the measured fringe ceiling rather than five times it.
"""

import unittest

import numpy as np
from PIL import Image

from pipelines import qwen_studio_background


BACKDROP = (156, 214, 251)  # Q02's measured sampled backdrop
RIBBON = (88, 142, 216)     # Q02's measured mean ribbon colour
HAIR = (30, 24, 22)


def _plate(image, alpha):
    """Run separate_qwen_background with a stubbed matting backend."""

    class _Stub:
        @staticmethod
        def remove_background(_payload, use_schp=False):
            import io

            rgba = np.dstack((np.asarray(image), alpha))
            with io.BytesIO() as out:
                Image.fromarray(rgba, "RGBA").save(out, format="PNG")
                return out.getvalue()

    import pipelines.birefnet_service as birefnet

    original = birefnet.admitted_background_removal
    birefnet.admitted_background_removal = _Stub
    try:
        return qwen_studio_background.separate_qwen_background(image)
    finally:
        birefnet.admitted_background_removal = original


def _scene(ribbon_half_width):
    """A head with a solid body and one ribbon of the given half-width."""
    h, w = 200, 200
    rgb = np.full((h, w, 3), BACKDROP, np.uint8)
    alpha = np.zeros((h, w), np.uint8)
    rgb[60:160, 70:130] = HAIR
    alpha[60:160, 70:130] = 255
    cx = 150
    strip = slice(cx - ribbon_half_width, cx + ribbon_half_width + 1)
    rgb[90:130, strip] = RIBBON
    alpha[90:130, strip] = 200
    # Join the ribbon to the head so it is one component, as a real matte is.
    rgb[105:112, 130:cx] = RIBBON
    alpha[105:112, 130:cx] = 200
    return Image.fromarray(rgb, "RGB"), alpha, (slice(90, 130), strip)


class ThinAccessoryTests(unittest.TestCase):
    def test_thin_ribbon_survives_the_halo_cleanup(self):
        """The Q02 geometry: a ribbon narrower than the erosion element."""
        image, alpha, box = _scene(ribbon_half_width=2)
        _, _, foreground_alpha, _ = _plate(image, alpha)
        kept = (foreground_alpha[box] > 0).mean()
        self.assertGreater(kept, 0.9, "a thin accessory was deleted as halo")

    def test_wide_ribbon_is_unaffected(self):
        image, alpha, box = _scene(ribbon_half_width=20)
        _, _, foreground_alpha, _ = _plate(image, alpha)
        self.assertGreater((foreground_alpha[box] > 0).mean(), 0.9)

    def test_thin_and_wide_ribbons_are_treated_alike(self):
        """Width alone must not decide whether an accessory is kept."""
        kept = []
        for half in (2, 20):
            image, alpha, box = _scene(ribbon_half_width=half)
            _, _, foreground_alpha, _ = _plate(image, alpha)
            kept.append((foreground_alpha[box] > 0).mean())
        self.assertLess(abs(kept[0] - kept[1]), 0.1, kept)

    def test_pale_fringe_is_still_removed(self):
        """The defect the cleanup exists for: an opaque near-backdrop fringe."""
        h, w = 200, 200
        rgb = np.full((h, w, 3), BACKDROP, np.uint8)
        alpha = np.zeros((h, w), np.uint8)
        rgb[60:160, 70:130] = HAIR
        alpha[60:160, 70:130] = 255
        # One ring of pale pixels BiRefNet wrongly called fully opaque.
        fringe = np.zeros((h, w), bool)
        fringe[59:161, 69:131] = True
        fringe[60:160, 70:130] = False
        rgb[fringe] = (150, 209, 246)  # within 10 of the backdrop
        alpha[fringe] = 255
        _, _, foreground_alpha, _ = _plate(Image.fromarray(rgb, "RGB"), alpha)
        self.assertEqual(foreground_alpha[fringe].max(), 0.0, "pale halo survived")

    def test_opaque_subject_interior_is_untouched(self):
        image, alpha, _ = _scene(ribbon_half_width=2)
        _, _, foreground_alpha, _ = _plate(image, alpha)
        self.assertTrue((foreground_alpha[80:140, 80:120] == 1.0).all())


if __name__ == "__main__":
    unittest.main()
