"""Experimental pixel write contract for a garment proposal in source coordinates."""
import cv2
import numpy as np


def garment_edit(source, proposal, source_cloth, source_neck, protected, uncertain,
                 target_cloth, target_neck):
    """Return a diagnostic preview and explicit uncovered ownership."""
    blocked = protected | uncertain
    source_editable = (source_cloth | source_neck) & ~blocked
    # New skin needs contact with visible source neck and target fabric.
    known_neck = source_neck & ~blocked & ~target_cloth
    skin = target_neck & ~target_cloth & ~blocked
    _, labels = cv2.connectedComponents(skin.astype(np.uint8), connectivity=8)
    contact = cv2.dilate(target_cloth.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    connected = np.intersect1d(labels[known_neck & skin], labels[skin & contact])
    continuation = skin & np.isin(labels, connected) & (labels > 0)
    replace_fabric = source_editable & target_cloth
    reveal_skin = source_editable & source_cloth & ~source_neck & continuation
    write = replace_fabric | reveal_skin
    out = source.copy()
    out[write] = proposal[write]
    return out, {
        "editable": source_editable, "fabric": replace_fabric, "new_skin": reveal_skin,
        "unresolved_cloth": source_cloth & ~write & ~blocked,
        "blocked_target_cloth": target_cloth & blocked,
    }
