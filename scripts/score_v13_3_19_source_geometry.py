"""Score the source-side editable region using approved pilot masks only after selection."""
import json
from pathlib import Path
import numpy as np
from pipelines.uniform_swap.ontology_registry import BISENET_PROTECTED_FACE, SCHP_CLOTHING_CLASSES

root = Path("outputs/production_acceptance/pa04_v13_3_13/multi_image_pilot")
results = {}
for label in sorted((root/"correction_review").glob("pilot-*.npz")):
    with np.load(label) as ref, np.load(root/"execution"/label.stem/"baseline/source_cache.npz") as src:
        a = np.isin(src["schp"], tuple(SCHP_CLOTHING_CLASSES))
        b = src["bisenet"] == 16
        protected = np.isin(src["bisenet"], tuple(BISENET_PROTECTED_FACE)+(17,))
        protected |= src["hair"].astype(bool) | src["face"].astype(bool) | (src["schp"] == 2)
        editable = (a & b) & ~protected & ~src["accessory"].astype(bool)
        scored = ref["scored"] & ~ref["excluded"] & src["valid_domain"].astype(bool)
        garment = ref["garment"] & scored
        results[label.stem] = dict(annotated_garment=int(garment.sum()), editable_garment=int((editable&garment).sum()),
            annotated_objects={key:int((editable&ref[key]&scored).sum()) for key in ref.files
                               if key.startswith(("bow-","tie-"))})
Path("outputs/production_acceptance/v13_3_19/pilot_source_geometry.json").write_text(json.dumps(results,indent=2))
