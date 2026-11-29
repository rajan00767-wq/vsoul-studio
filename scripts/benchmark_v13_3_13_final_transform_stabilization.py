"""Bounded local SAM ablations downstream of frozen corroborated presence."""
import time

import cv2
import numpy as np

from benchmark_v13_3_13_localized_accessory import points
from diagnose_v13_3_13_quality_ceiling import read, save
from finalize_v13_3_13_pa04 import OUT, finalize, unmix_supported_hair
from stabilize_v13_3_13_p2 import FROZEN, replay_owner, weights
from validate_v13_3_13_final_transforms import main, transform
from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES


def bbox(mask):
    y, x = np.nonzero(mask)
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def overlap(mask, reference):
    return dict(pixels=int(mask.sum()), overlap=int((mask & reference).sum()),
                iou=float((mask & reference).sum() / max(1, (mask | reference).sum())))


def decode(cache, crop, prompt_box, positives, torch, predictor, *, normalized=False, reflected=False):
    x0, y0, x1, y1 = crop
    x, y, right, bottom = prompt_box
    width, height = x1-x0, y1-y0
    image = cache["source"][y0:y1, x0:x1]
    factor = 800 / cache["source"].shape[1] if normalized else 1
    size = round(width*factor), round(height*factor)
    scale = np.array(size) / (width,height)
    pos = ((np.asarray(positives, dtype=np.float32) - (x0,y0) + .5) * scale - .5).astype(np.float32)
    box = ((np.array([[x,y],[right-1,bottom-1]]) - (x0,y0) + .5)*scale - .5).astype(np.float32)
    if size != (width,height):
        image = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    if reflected:
        image = image[:, ::-1]
        pos[:,0] = (size[0]-1) - pos[:,0]
        box[:,0] = (size[0]-1) - box[::-1,0]
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
        predictor.set_image(np.ascontiguousarray(image))
        masks,_,_ = predictor.predict(point_coords=pos, point_labels=np.ones(len(pos), np.int32),
            box=box.reshape(-1), multimask_output=False)
    torch.cuda.synchronize()
    mask = masks[0].astype(np.uint8)
    if reflected:
        mask = mask[:, ::-1]
    result = np.zeros(cache["valid_domain"].shape, bool)
    result[y0:y1,x0:x1] = cv2.resize(mask,(width,height),interpolation=cv2.INTER_NEAREST)>0
    return result & cache["valid_domain"]


class Experiment:
    target = OUT / "final_transform_stabilization"

    def segment(self, cache, control, audit, latency, torch, predictor, path, *, normalized_only=False):
        """Use only accepted plans and source evidence. Run four isolated decodes per accepted ROI."""
        arms = {name:np.zeros_like(control) for name in ("context_only","prompts_only","expanded","normalized_local")}
        if normalized_only:
            arms = {"normalized_local": arms["normalized_local"]}
        time_ms = dict.fromkeys(arms, 0.)
        local_regions = {}
        plans = []
        valid = cache["valid_domain"]
        vx,vy,vr,vb = bbox(valid)
        _,width = valid.shape
        face = cache["face"]
        face_x = float(np.nonzero(face)[1].mean()) if face.any() else width/2
        generated = np.zeros_like(control)
        for i, region in enumerate(latency["regions"]):
            if region["decision"] != "accept":
                continue
            x,y,r,b = region["crop"]
            crop = (max(x,vx),max(y,vy),min(r,vr),min(b,vb))
            seed = audit[f"region_{i}_seed"]
            footprint = audit[f"region_{i}_footprint"]
            original = [(x+px,y+py) for px,py in region["positives"]]
            bx,by,br,bb = region["prompt_box"]
            base_box = (x+bx, y+by, x+br+1, y+bb+1)
            base_box = (max(crop[0],base_box[0]),max(crop[1],base_box[1]),
                        min(crop[2],base_box[2]),min(crop[3],base_box[3]))
            # Source mask expansion is observational. The independently labeled
            # dress and bow are loaded only by evaluate(), after all votes.
            cloth = np.isin(cache["schp"],tuple(SCHP_CLOTHING_CLASSES)) & (cache["bisenet"]==16)
            supported = footprint | (cache["legacy_accessory"] & cache["accessory"] & ~cloth)
            roi = np.zeros_like(valid)
            roi[crop[1]:crop[3],crop[0]:crop[2]] = True
            _, labels = cv2.connectedComponents((supported & roi & valid).astype(np.uint8))
            components = np.unique(labels[seed & (labels>0)])
            support = seed | np.isin(labels,components)
            generated |= support
            box = bbox(support)
            pad = round(.28*max(box[2]-box[0],box[3]-box[1]))
            context=(max(vx,box[0]-pad),max(vy,box[1]-pad),min(vr,box[2]+pad),min(vb,box[3]+pad))
            context=(min(context[0],crop[0]),min(context[1],crop[1]),max(context[2],crop[2]),max(context[3],crop[3]))
            safe = (seed & ~cache["head_neck"] & valid)
            stable = points(safe, 5, max(2,round(width/80)))
            stable = stable or original
            flip = (box[0]+box[2])/2 < face_x
            specifications = {
                "context_only":(context,base_box,original,False,False),
                "prompts_only":(crop,base_box,stable,False,False),
                "expanded":(context,box,stable,False,False),
                "normalized_local":(context,box,stable,True,flip),
            }
            for arm in arms:
                local, bounds, positive, scale, reflect = specifications[arm]
                t = time.perf_counter()
                decoded = decode(cache,local,bounds,positive,torch,predictor,normalized=scale,reflected=reflect)
                arms[arm] |= decoded
                if normalized_only:
                    local_regions[f"region_{i}_raw"] = decoded
                    local_regions[f"region_{i}_footprint"] = support
                time_ms[arm] += (time.perf_counter()-t)*1000
            plans.append(dict(region=i,crop=crop,expanded_context=context,baseline_box=base_box,
                              expanded_box=box,historical_positives=original,stable_positives=stable,reflected=flip))
        # Keep the reviewed controls as the delivery selection until the offline
        # ablations establish a consistently better rule across poses.
        evidence = dict(masks=arms, runtime_ms=time_ms, plans=plans, expanded_proposal=generated)
        if normalized_only:
            evidence["local_regions"] = local_regions
        return control, evidence

    def evaluate(self, cache, prior, original, photo, owner, proposal, audit, local, kind, params, path):
        with np.load(FROZEN/"aligned_annotations.npz") as native:
            annotation = {key:transform(native[key].astype(bool),kind,params) for key in
                          ("original_dress","bow_complete","ambiguous","overlap_contested")}
        valid = cache["valid_domain"] & ~annotation["ambiguous"] & ~annotation["overlap_contested"]
        bow = annotation["bow_complete"] & valid
        dress = annotation["original_dress"] & valid & ~bow
        reference = audit["forward_reference"]
        vest = photo[1]>=128
        trace = {
            "legacy":cache["legacy_accessory"],"H":cache["accessory"], "recovered":prior.accessory,
            "SCHP_cloth":np.isin(cache["schp"],tuple(SCHP_CLOTHING_CLASSES)),
            "BiSeNet_cloth":cache["bisenet"]==16, "raw_SAM":original,
            "initial_owner":replay_owner(cache,prior,original).accessory, "final_owner":owner.accessory,
            "effective_source":weights(photo)[:,:,:2].sum(axis=2)>=.5,
        }
        for i in range(len(audit)):
            key=f"region_{i}_seed"
            if key not in audit:
                break
            for label in ("seed","footprint"):
                trace[f"region_{i}_{label}"] = audit[f"region_{i}_{label}"]
        result = dict(trace={key:{**overlap(mask,reference),"dress_px":int((mask&dress).sum()),
            "dress_on_vest_px":int((mask&dress&vest).sum()),"bow_px":int((mask&bow).sum())}
            for key,mask in trace.items()})
        extra = owner.accessory & ~reference
        result["ownership_extra"] = dict(total=int(extra.sum()),dress=int((extra&dress).sum()),
            ambiguous=int((extra&~valid).sum()),other_valid=int((extra&valid&~dress).sum()))
        save("annotated_dress_on_vest", dress&vest&trace["effective_source"], directory=path)
        save("mirror_or_translation_owned_dress", dress&vest&owner.accessory, directory=path)
        plate, support, bg, confidence = unmix_supported_hair(cache,owner)
        bright = read(path/"white_transition_rgb_mask.png")>0
        source=cache["source"]
        near_bg=(np.max(np.abs(source.astype(float)-bg),axis=2)<=8) if bg is not None else np.zeros_like(bright)
        result["halo"] = dict(source_background=bg,confidence=confidence,bright=int(bright.sum()),
            source_near_background=int((bright&near_bg).sum()),
            alpha_median=float(np.median(np.maximum.reduce(photo[1:])[bright])) if bright.any() else None,
            matte_median=float(np.median(cache["matte"][bright])) if bright.any() else None,
            supported_unmix=int(support.sum()),bright_supported=int((bright&support).sum()),
            bright_hair=int((bright&owner.hair).sum()),bright_bow=int((bright&owner.accessory).sum()))
        np.savez_compressed(path/"halo_attribution.npz", bright=bright, near_estimated_background=near_bg&bright,
            matte=cache["matte"], support=support, before=cache["source_rgb"], after=plate)
        if local:
            result.update(runtime_ms=local["runtime_ms"],plans=local["plans"],
                          expanded_proposal=overlap(local["expanded_proposal"],reference), arms={})
            for i,plan in enumerate(local["plans"]):
                pos=plan["historical_positives"]
                result["plans"][i]["historical_dress_prompts"] = sum(bool(dress[y,x]) for x,y in pos)
                result["plans"][i]["historical_bow_prompts"] = sum(bool(bow[y,x]) for x,y in pos)
            for name, mask in local["masks"].items():
                t=time.perf_counter()
                alt, owned,*_=finalize(cache,prior,mask)
                composite_ms=(time.perf_counter()-t)*1000
                result["arms"][name] = dict(raw=overlap(mask,reference), owned=overlap(owned.accessory,reference),
                    effective_dress_on_vest=int((dress&(alt[1]>=128)&(weights(alt)[:,:,:2].sum(axis=2)>=.5)).sum()),
                    owned_dress_on_vest=int((dress&(alt[1]>=128)&owned.accessory).sum()),
                    composite_ms=composite_ms)
                destination=path/name
                destination.mkdir(exist_ok=True)
                for key,array in dict(composite=alt[0],raw=mask,owned=owned.accessory,joint_alpha=alt[3]).items():
                    save(key,array,directory=destination)
        return result


if __name__ == "__main__":
    main(robust=True, experiment=Experiment())
