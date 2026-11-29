"""Opt-in packed-token protection for the four-step FlowMatch Euler route."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def semantic_regions(face, hair, ear, neck, cloth, uncertain_accessory, editable, weighted, *, verified_accessory=None):
    """Give garment evidence veto power over hard protection."""
    kernel = np.ones((3, 3), np.uint8)
    verified_head = (face | hair | ear) & ~uncertain_accessory
    if verified_accessory is not None:
        verified_head |= verified_accessory
    verified_head &= ~cloth
    interior = cv2.erode(verified_head.astype(np.uint8), kernel) > 0
    transition = (verified_head | neck) & ~cloth & ~interior
    changeable = (editable | cloth) & ~interior & ~transition
    hard = interior & ~changeable
    # The map is defined on the native 16x16 packed latent grid.
    height, width = face.shape
    grid = (width // 16, height // 16)
    if height % 16 or width % 16 or not all(grid):
        raise ValueError("Protection dimensions must be divisible by 16")
    fraction = lambda mask: cv2.resize(mask.astype(np.float32), grid, interpolation=cv2.INTER_AREA)
    blocked = fraction(cloth | changeable) > 0
    hard_fraction = fraction(hard)
    weights = np.where(hard_fraction == 1, 1.0, 0.0).astype(np.float32)
    if weighted:
        partial = np.minimum(.65, hard_fraction + .35 * fraction(transition))
        weights = np.where(weights > 0, weights, partial)
    weights[blocked] = 0
    return hard, transition, changeable, weights


class FlowProtection:
    def __init__(self, source, keep, seed):
        self.source = source
        self.keep = keep
        self.noise = torch.randn(source.shape, generator=torch.Generator(device="cpu").manual_seed(seed),
                                 dtype=torch.float32).to(device=source.device, dtype=source.dtype)
        self.steps = None

    def apply(self, scheduler, step, latents):
        if self.steps is None:
            if scheduler.__class__.__name__ != "FlowMatchEulerDiscreteScheduler":
                raise ValueError("Experimental protection requires FlowMatch Euler")
            self.steps = tuple(float(value) for value in scheduler.sigmas)
        index = step + 1
        if scheduler.step_index != index or len(self.steps) != len(scheduler.timesteps) + 1:
            raise ValueError("Unexpected FlowMatch Euler scheduler position")
        if latents.shape != self.source.shape or latents.dtype != self.source.dtype or latents.device != self.source.device:
            raise ValueError("Source and current latents must have matching layout")
        sigma = self.steps[index]
        held = torch.lerp(self.source, self.noise, sigma) if sigma else self.source
        return torch.lerp(latents, held, self.keep)


def event(profile, phase, start):
    if profile is None:
        return
    record = {"phase": phase, "seconds": time.perf_counter() - start}
    if torch.cuda.is_available():
        record.update(allocated_mib=torch.cuda.memory_allocated() / 2**20,
                      reserved_mib=torch.cuda.memory_reserved() / 2**20,
                      peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    try:
        import psutil
        record["process_rss_mib"] = psutil.Process().memory_info().rss / 2**20
    except ImportError:
        pass
    with Path(profile).open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
