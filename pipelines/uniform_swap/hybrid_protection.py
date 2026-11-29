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


def restore_native_boundary(source, generated, alpha, source_head, target_head,
                            target_background, blocked, held, source_background):
    """Restore shared source head boundaries without covering target neck or fabric."""
    shared_head = source_head & target_head & (alpha >= 230)
    if np.count_nonzero(shared_head & held) == 0:
        return generated.copy(), np.zeros_like(alpha), source.copy()
    reference_error = np.abs(source[shared_head & held].astype(np.float32) - generated[shared_head & held])
    if np.median(reference_error) > 20:
        return generated.copy(), np.zeros_like(alpha), source.copy()

    eligible = source_head & ~blocked & ~held & ((alpha >= 230) & target_head)
    corrected = source.copy()
    if source_background is not None:
        # Restore fine source exterior only where target parsing and matte agree
        # it is a head edge or background, and never where either declares cloth.
        exterior = source_head & ~blocked & ~held & (alpha >= 24) & (alpha < 230)
        exterior &= target_head | target_background
        weights = alpha[exterior, None].astype(np.float32) / 255
        unmixed = (source[exterior].astype(np.float32) - (1 - weights) * source_background) / weights
        corrected[exterior] = np.rint(unmixed).clip(0, 255).astype(np.uint8)
        eligible |= exterior

    opacity = np.where(eligible, alpha, 0).astype(np.uint8)
    mix = opacity[eligible, None].astype(np.float32) / 255
    result = generated.copy()
    result[eligible] = np.rint(
        corrected[eligible].astype(np.float32) * mix + generated[eligible] * (1 - mix)
    ).astype(np.uint8)
    return result, opacity, corrected
