"""CPU preparation for direct desktop Uniform Swap only."""

import cv2
import numpy as np
from PIL import Image, ImageOps


def visible_reference(reference):
    """Crop transparent template padding before discarding alpha. Keep opaque photos intact."""
    if 'A' not in reference.getbands() and 'transparency' not in reference.info:
        return reference.convert('RGB')
    rgba = reference.convert('RGBA')
    alpha = rgba.getchannel('A')
    bounds = alpha.point(lambda value: 255 if value > 128 else 0).getbbox()
    if not bounds or min(bounds[2] - bounds[0], bounds[3] - bounds[1]) < 8:
        raise ValueError('Uniform reference has no usable visible garment')
    cropped = rgba.crop(bounds)
    white = Image.new('RGB', cropped.size, 'white')
    white.paste(cropped, mask=cropped.getchannel('A'))
    return white


def _vest_features(image):
    """Look for two navy panels, a narrowing light front and a high checked neck."""
    rgb = np.asarray(image.resize((320, 240), Image.Resampling.LANCZOS), dtype=np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    navy = (blue > red + 14) & (blue > green) & (red < 90) & (blue < 155)
    sides = min(navy[78:183, 48:89].mean(), navy[78:183, 231:272].mean())
    top = navy[65:92, 100:220].mean()
    bottom = navy[175:215, 100:220].mean()
    vest = sides > .68 and top < .25 and bottom > top + .30
    neck = red[4:75, 133:187]
    texture = min(np.abs(np.diff(neck, axis=ax)).mean() for ax in (0, 1))
    pale_check = ((blue - red > 10) & (red > 130))[4:75, 133:187].mean() > .35
    band = vest and pale_check and texture > 3 and navy[:22].mean() < .03
    badge = None
    if vest:
        cyan = ((blue > 150) & (red < 65) & (green > 70)).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(cyan)
        for x, y, w, h, area in stats[1:]:
            if (y > 85 and (x + w < 135 or x > 185) and 12 <= w <= 65
                    and .55 < h / w < 1.35 and area > .32 * w * h):
                badge = 'right' if x > 185 else 'left'
                break
    return vest, band, badge


def direct_instructions(garment, collar_type):
    vest, band, badge = _vest_features(garment)
    mandarin = collar_type == 'MANDARIN' or (collar_type == 'UNKNOWN' and band)
    prompt = (
        'Replace all clothing in image 1 with the uniform in image 2. Remove the original '
        'outerwear and undershirt completely. Copy the reference neckline, fabric, layers, '
        'placket and buttons at the original shoulder width. '
    )
    negative = 'original outerwear, mixed garments, extra layers, altered expression, retouched skin, blur'
    if mandarin:
        prompt += ('Copy the short upright Mandarin collar. Its two rounded ends meet at the '
                   'center front just above the first button. ')
        negative += ', folded collar, pointed collar, open shirt neckline'
    if vest:
        prompt += 'Fit the matte navy V-neck vest over the shirt. '
        if band:
            prompt += 'Match the pale blue microcheck fabric and white buttons. '
        negative += ', denim jacket, missing vest, shiny vest'
    if badge:
        prompt += f'Keep the blue badge on the viewer’s {badge} where visible. '
    else:
        prompt += 'Copy only insignia visible on the reference. '
    prompt += (
        'Preserve the exact face, expression, gaze, skin tone, hair, hair accessories, '
        'earrings, body proportions and framing of image 1. Remove neck jewellery. '
        'Use soft frontal studio lighting on the face, hair, neck and uniform. '
        'Keep natural depth and soft fabric folds.'
    )
    return prompt, negative + ', direct sunlight, hard eye shadows, glare, blown highlights'


def conditioning_reference(garment):
    return ImageOps.contain(garment, (672, 880), Image.Resampling.LANCZOS)
