"""SFace calibration over authorized, identity-disjoint pair manifests."""

from math import sqrt


def wilson(errors, count, z=1.96):
    if not count:
        return None
    proportion = errors / count
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    margin = z * sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count)) / denominator
    return [max(0., center - margin), min(1., center + margin)]


def score_pairs(pairs, observe, *, frozen_threshold=None):
    """Observe authorized inputs, then report a pre-frozen threshold if supplied."""
    pairs = tuple(pairs)
    seen = {}
    seen_images = {}
    pair_ids = set()
    for pair in pairs:
        if pair["split"] not in {"calibration", "holdout"}:
            raise ValueError("Unsupported split")
        if pair.get("authorized") is not True:
            raise ValueError("Every pair must be explicitly authorized")
        if pair["id"] in pair_ids:
            raise ValueError("Duplicate pair ID")
        pair_ids.add(pair["id"])
        if pair["left"]["sha256"] == pair["right"]["sha256"]:
            raise ValueError("Duplicate image in comparison pair")
        for side in ("left", "right"):
            item = pair[side]
            if not item["identity"] or not item["session"]:
                raise ValueError("Missing identity or session")
            if seen.setdefault(item["identity"], pair["split"]) != pair["split"]:
                raise ValueError("Identity crosses calibration and holdout")
            provenance = (item["identity"], item["session"], pair["split"])
            if seen_images.setdefault(item["sha256"], provenance) != provenance:
                raise ValueError("Image has conflicting identity, session or split")

    observations = []
    for pair in sorted(pairs, key=lambda item: item["id"]):
        left, right = pair["left"], pair["right"]
        genuine = left["identity"] == right["identity"]
        score, left_status, right_status = observe(left, right)
        if score is not None and not -1.00001 <= score <= 1.00001:
            raise ValueError("Invalid SFace cosine")
        observations.append({
            "id": pair["id"], "split": pair["split"], "score": score, "genuine": genuine,
            "same_session": left["session"] == right["session"],
            "edited": bool(left.get("edited") or right.get("edited")), "hard_impostor": bool(pair.get("hard_impostor")),
            "detection_status": [left_status, right_status], "identities": [left["identity"], right["identity"]],
        })

    if frozen_threshold is not None and not -1 <= frozen_threshold <= 1:
        raise ValueError("A frozen calibration threshold must be a cosine value")
    summary = {}
    for split in ("calibration", "holdout"):
        summary[split] = {}
        for genuine in (True, False):
            rows = [r for r in observations if r["split"] == split and r["genuine"] == genuine]
            scored = [r for r in rows if r["score"] is not None]
            result = {"pairs": len(rows), "abstentions": len(rows) - len(scored),
                      "cross_session_pairs": sum(not r["same_session"] for r in rows),
                      "edited_pairs": sum(r["edited"] for r in rows),
                      "hard_impostor_pairs": sum(r["hard_impostor"] for r in rows)}
            if frozen_threshold is not None:
                unique = set()
                independent = []
                for row in scored:
                    ids = set(row["identities"])
                    if ids.isdisjoint(unique):
                        independent.append(row)
                        unique.update(ids)

                def error(row):
                    return (row["score"] >= frozen_threshold) != genuine

                result.update({
                    "error_rate_among_scored": sum(map(error, scored)) / len(scored) if scored else None,
                    "independent_pairs": len(independent),
                    "independent_wilson_95": wilson(sum(map(error, independent)), len(independent)),
                })
            summary[split]["genuine" if genuine else "impostor"] = result
    for row in observations:
        del row["identities"]
    return {"identity_acceptance": "unqualified", "frozen_threshold": frozen_threshold,
            "summary": summary, "observations": observations}
