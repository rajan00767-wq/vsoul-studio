import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from pipelines.uniform_swap.generation_protection import FlowProtection, semantic_regions


def test_cloth_veto_on_mixed_packed_tokens_and_hard_neck_exclusion():
    shape = (64, 64)
    face = np.zeros(shape, bool)
    face[:35, :51] = True
    neck = np.zeros_like(face)
    neck[35:52, :51] = True
    cloth = np.zeros_like(face)
    cloth[21, 21] = True
    empty = np.zeros_like(face)
    hard, transition, edit, weights = semantic_regions(face, empty, empty, neck, cloth, empty, cloth, True)
    assert weights[1, 1] == 0
    assert weights[1, 2] == 1
    assert 0 < weights[2, 2] < 1
    assert not np.any(hard & neck)
    assert np.all(transition[neck])
    assert edit[21, 21]


def test_flow_trajectory_matches_scheduler_and_does_not_mutate_source():
    scheduler = FlowMatchEulerDiscreteScheduler()
    scheduler.set_timesteps(4)
    scheduler.set_begin_index(0)
    source = torch.ones(1, 3, 4)
    original = source.clone()
    keep = torch.tensor([[[1.], [0.], [.4]]])
    protect = FlowProtection(source, keep, 42)
    current = torch.zeros_like(source)
    for step, timestep in enumerate(scheduler.timesteps):
        current = scheduler.step(torch.zeros_like(current), timestep, current).prev_sample
        mixed = protect.apply(scheduler, step, current)
        if step == 3:
            held = source
        else:
            held = scheduler.scale_noise(source, scheduler.timesteps[step+1:step+2], protect.noise)
        torch.testing.assert_close(mixed, current * (1 - keep) + held * keep)
    torch.testing.assert_close(source, original)


def test_verified_accessory_can_be_protected_but_does_not_override_cloth():
    shape = (64, 64)
    accessory = np.zeros(shape, bool)
    accessory[8:52, 8:52] = True
    uncertain = accessory.copy()
    empty = np.zeros(shape, bool)
    cloth = empty.copy()
    cloth[24, 24] = True
    hard, _, _, weights = semantic_regions(
        empty, empty, empty, empty, cloth, uncertain, empty, False,
        verified_accessory=accessory,
    )
    assert hard[40, 40]
    assert weights[2, 2] == 1
    assert not hard[24, 24]
    assert weights[1, 1] == 0
