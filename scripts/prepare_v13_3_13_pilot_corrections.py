"""Stage local, human-reviewable edits to the approved provisional pilot exports."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PILOT = Path("outputs/production_acceptance/pa04_v13_3_13/multi_image_pilot")
OUT = PILOT / "correction_review"
WHITE = "pilot-c4b24da06340d85c"
PINK = "pilot-f3e347666b311d00"


def polygon(size, *polys):
    result = Image.new("1", size)
    draw = ImageDraw.Draw(result)
    for poly in polys:
        draw.polygon([tuple(point) for point in poly], fill=1)
    return np.asarray(result).astype(bool)


def mask(folder, name):
    return np.asarray(Image.open(folder / "export" / "masks" / f"{name}.png")) > 0


def preview(path, rgb, layers):
    overlay = rgb.copy()
    for selected, color in layers:
        overlay[selected] = np.round(rgb[selected]*.40 + .60*np.array(color)).astype(np.uint8)
    image = Image.fromarray(overlay)
    image.thumbnail((550,720))
    image.save(path)


def main():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((PILOT/"pilot_manifest.json").read_text())
    bundle = {}
    for row in (s for s in manifest["slots"] if s.get("id")):
        ident = row["id"]
        if row["status"] != "APPROVED FOR ANNOTATION" and not (
            row["category"] == "No-bow portrait" and row["status"] == "READY FOR ANNOTATION"):
            raise ValueError(f"Source permission not recorded for {ident}")
        if row["status"] == "APPROVED FOR ANNOTATION" and not row.get("annotation_permission"):
            raise ValueError(f"Permission evidence missing for {ident}")
        source = Path(row["source"])
        assert hashlib.sha256(source.read_bytes()).hexdigest() == row["file_sha256"]
        rgb = np.asarray(Image.open(source).convert("RGB"))
        root = PILOT/"sessions"/ident
        folders = {"shared":root}
        folders.update({view.name:view for view in root.iterdir() if view.is_dir() and
                        view.name.startswith(("bow-","tie-")) and (view/"export").exists()})
        garment = mask(root,"original_dress")
        before = garment.copy()
        h, w = garment.shape
        if ident == WHITE:
            # Trace the original source using the 0.8x review view as a coordinate aid.
            def native(points):
                return [(round(x/.8),round(y/.8)) for x,y in points]
            arms = polygon((w,h),
                native([(124,308),(138,311),(149,339),(155,374),(155,410),(150,446),(147,478),
                    (147,511),(151,551),(157,586),(170,625),(184,664),(207,719),(152,719),
                    (134,679),(116,639),(103,601),(95,562),(91,526),(91,487),(93,450),
                    (95,403),(98,358),(107,328)]),
                native([(380,422),(395,421),(406,441),(418,467),(426,498),(429,532),
                    (426,570),(423,612),(420,648),(418,686),(418,719),(360,719),
                    (369,689),(374,655),(378,612),(376,572),(372,530),(368,498),(371,466)]),
                native([(181,254),(195,248),(216,260),(241,265),(269,268),(289,258),
                    (287,278),(281,306),(269,321),(254,326),(237,324),(221,315),(206,300),(190,279)]))
            garment &= ~arms
        if ident == PINK:
            foreground = polygon((w,h),[(105,224),(124,220),(144,218),(156,223),(173,230),
                (193,230),(214,228),(230,228),(244,230),(253,238),(251,250),(244,255),
                (228,253),(211,253),(194,252),(188,260),(189,278),(186,295),(178,311),
                (164,321),(149,324),(132,321),(119,313),(110,299),(106,284),(109,268),(118,249),
                (109,253),(102,248),(102,234)])
            garment &= ~foreground
        parts = {}
        objects = {view:mask(folder,"bow_complete") for view,folder in folders.items() if view!="shared"}
        if ident == WHITE:
            bow = objects["bow-01"]
            contours = json.loads((folders["bow-01"]/"annotation_session.json").read_text())["classes"]["bow_outline"]
            tails = polygon((w,h),*(item["points"] for item in contours[1:])) & bow
            yy = np.arange(h)[:,None]
            parts = {"loops":bow & ~tails & (yy < 239), "knot":bow & ~tails & (yy >= 239), "tails":tails}
            assert np.array_equal(np.logical_or.reduce(list(parts.values())),bow)
            preview(OUT/"white_ribbon_parts.png",rgb,zip(parts.values(),[(72,184,255),(245,190,36),(80,230,128)]))
        if ident in (WHITE,PINK):
            preview(OUT/f"{'white' if ident==WHITE else 'pink'}_garment_before.png",rgb,[(before,(34,200,145))])
            preview(OUT/f"{'white' if ident==WHITE else 'pink'}_garment_correction.png",rgb,
                    [(garment,(34,200,145)),(before & ~garment,(245,68,77))])
        hair = np.logical_or.reduce([mask(root,name) for name in ("scalp_hair","upper_braid","lower_braid","fine_hair_strands")])
        excluded = np.logical_or.reduce([mask(folder,"ambiguous") | np.asarray(
            Image.open(folder/"export"/"overlap_contested.png")).astype(bool) for folder in folders.values()])
        foreground = [garment,hair,*objects.values()]
        overlap = np.sum(foreground,axis=0)>1
        gaps = np.logical_or.reduce([mask(folder,"legitimate_gaps") for folder in folders.values()])
        excluded |= overlap
        scored = (np.logical_or.reduce(foreground) | gaps) & ~excluded
        output = OUT/f"{ident}.npz"
        np.savez_compressed(output,scored=scored,garment=garment,hair=hair,gaps=gaps,excluded=excluded,
                            **objects,**{f"part_{name}":value for name,value in parts.items()})
        bundle[ident] = dict(file=output.name,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            source_sha256=row["file_sha256"],garment_removed_px=int((before&~garment).sum()),
            scored_px=int(scored.sum()),objects={name:int((value&scored).sum()) for name,value in objects.items()})
    (OUT/"review_manifest.json").write_text(json.dumps({"status":"PENDING_CORRECTION_APPROVAL",
        "sources":bundle,"source_permission_checked":True,"matching_pattern":"UNVERIFIED"},indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
