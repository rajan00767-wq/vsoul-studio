"""Conservative source ownership on the packed Qwen latent grid."""
import numpy as np


def token_any(mask):
    height, width = mask.shape
    if height % 16 or width % 16:
        raise ValueError("Packed protection requires dimensions divisible by 16")
    return mask.reshape(height // 16, 16, width // 16, 16).any(axis=(1, 3))


def conservative_regions(face, hair, ears, neck, cloth, uncertain, editable, valid):
    """Protect fully supported head tokens, leaving all collar/neck tokens free."""
    head = face | hair | ears
    conflicts = cloth | uncertain | editable | neck | ~valid
    hard = head & ~conflicts
    weights = ~token_any(~hard)
    transition = (head | neck) & valid & ~cloth & ~hard
    changeable = valid & (editable | cloth | neck)
    return hard, transition, changeable, weights.astype(np.float32)


def expand(weights):
    return np.repeat(np.repeat(weights, 16, axis=0), 16, axis=1)
