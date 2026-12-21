"""Read a job-local, operator-approved semantic bundle for the saved decoder."""

from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pipelines.studio_neck_compositing import VerifiedNeckInputs


def load_reviewed_semantics(pilot_directory, reviewed_sha256):
    """Validate exact bytes before translating approved masks to compositor planes."""
    directory = Path(pilot_directory).resolve()

    def read(relative, expected=None):
        path = directory / relative
        if path.resolve() != path or not path.resolve().is_relative_to(directory):
            raise ValueError("Semantic artifact escapes the job directory")
        data = path.read_bytes()
        if expected is not None and sha256(data).hexdigest() != expected:
            raise ValueError(f"Semantic artifact checksum mismatch: {relative}")
        return data

    review = json.loads(read("semantic_review/review.json", reviewed_sha256))
    if (review.get("version") != "studio-semantic-review-v1" or review.get("operator_approved") is not True
            or not str(review.get("operator", "")).strip() or type(review.get("blending_required")) is not bool):
        raise ValueError("Explicit semantic and alignment review is required")

    labels = ("neck", "garment", "collar", "face", "hair", "accessories")

    def load_frame(kind):
        frame_bytes = read(f"semantic_{kind}_rgb.png")
        digest = sha256(frame_bytes).hexdigest()
        info = review[kind]
        manifest = json.loads(read(f"semantic_review/{kind}/manifest.json", info["annotation_sha256"]))
        with Image.open(io.BytesIO(frame_bytes)) as image:
            if image.mode != "RGB":
                raise ValueError("Expected the captured native RGB frame")
            size, pixels = image.size, sha256(image.tobytes()).hexdigest()
        if (manifest.get("frame_sha256") != digest or manifest.get("dimensions") != list(size)
                or manifest.get("coordinates") != "native_image_pixels_top_left"
                or manifest.get("annotation_version") != "vsoul-semantic-native-v1"
                or manifest.get("approval_status") != "HUMAN_APPROVED"
                or not str(manifest.get("operator", "")).strip() or set(manifest["masks"]) != set(labels)):
            raise ValueError("The approved annotation does not match the saved frame")

        def plane(name, checksum, *, binary):
            payload = read(f"semantic_review/{kind}/{name}", checksum)
            with Image.open(io.BytesIO(payload)) as image:
                if image.size != size or image.mode != "L":
                    raise ValueError("Expected native-size grayscale semantic planes")
                result = np.array(image)
            if binary and not np.isin(result, (0, 255)).all():
                raise ValueError("Approved semantic masks must be binary")
            return result > 0 if binary else result

        masks = {label: plane(f"{label}.png", manifest["masks"][label]["sha256"], binary=True) for label in labels}
        if not all(masks[label].any() for label in ("face", "hair", "garment")):
            raise ValueError("The reviewed frame is missing protection or garment masks")
        if ((masks["neck"] & (masks["face"] | masks["hair"] | masks["accessories"] | masks["garment"])).any()
                or (masks["collar"] & ~masks["garment"]).any()):
            raise ValueError("The reviewed masks still have unresolved ownership conflicts")
        matte = plane("matte.png", info["matte_sha256"], binary=False) if review["blending_required"] else None
        return pixels, masks, matte, info.get("face_geometry")

    source_sha, source, source_matte, source_geometry = load_frame("source")
    decoder_sha, decoder, decoder_matte, decoder_geometry = load_frame("decoder")
    provenance = f"job-local operator semantic review {reviewed_sha256}"
    if not review["blending_required"]:
        return VerifiedNeckInputs(False, provenance, source_sha, decoder_sha)

    alignment = np.asarray(review["candidate_to_source"], dtype=np.float64)
    if (alignment.shape != (2, 3) or not np.isfinite(alignment).all()
            or not 0.65 ** 2 <= np.linalg.det(alignment[:, :2]) <= 1.65 ** 2
            or not np.allclose(alignment[:, :2].T @ alignment[:, :2],
                               np.eye(2) * np.linalg.det(alignment[:, :2]), atol=1e-5)):
        raise ValueError("Reviewed alignment must be a non-reflected similarity transform")

    return _verified_planes(provenance, source_sha, decoder_sha, alignment, source, decoder,
                            source_matte, decoder_matte, source_geometry, decoder_geometry)


def _verified_planes(provenance, source_sha, decoder_sha, alignment, source, decoder,
                     source_matte, decoder_matte, source_geometry, decoder_geometry):
    identity = dict(original_neck_mask=source["neck"], original_face_mask=source["face"],
                    authentic_head_neck_mask=source["neck"] | source["face"], original_hair_mask=source["hair"],
                    original_accessory_mask=source["accessories"], original_garment_mask=source["garment"],
                    birefnet_alpha=source_matte, metrics=source_geometry)
    # These are the existing compositor's label encodings, populated solely
    # from human masks. Neither legacy parser is loaded here.
    regions = np.zeros(decoder["neck"].shape, dtype=np.uint8)
    regions[decoder["face"]] = 1
    regions[decoder["neck"]] = 14
    regions[decoder["garment"]] = 16
    candidate = dict(schp_labels=np.zeros_like(regions), bisenet_res={"parsing": regions},
                     birefnet_alpha=decoder_matte, face_geometry=decoder_geometry,
                     protected_non_garment=decoder["hair"] | decoder["accessories"])
    return VerifiedNeckInputs(True, provenance, source_sha, decoder_sha, alignment, identity, candidate)




class AutomaticStudioSemanticProvider:
    """Adapt an already qualified automatic assessor to the private Studio interface.

    The assessor owns model admission, protection classes, and confidence
    decisions. Its output is tied to the native RGB pixels passed to it.
    """

    def __init__(self, assess, align, *, qualification):
        if not callable(assess) or not callable(align) or not qualification.strip():
            raise ValueError("Qualified automatic assessment and alignment are required")
        self.assess = assess
        self.align = align
        self.qualification = qualification

    def _assess(self, image):
        if image.mode != "RGB":
            raise ValueError("Expected native RGB semantic frame")
        evidence = self.assess(image)
        labels = {"neck", "garment", "collar", "face", "hair", "accessories"}
        shape = (image.height, image.width)
        if (evidence.get("status") != "QUALIFIED_AUTOMATIC"
                or evidence.get("rgb_sha256") != sha256(image.tobytes()).hexdigest()
                or evidence.get("qualification") != self.qualification):
            raise ValueError("Automatic semantics are unqualified for this frame")
        masks, matte, geometry = evidence["masks"], evidence["matte"], evidence["face_geometry"]
        if (set(masks) != labels or any(m.shape != shape or m.dtype != np.bool_ for m in masks.values())
                or matte.shape != shape or matte.dtype != np.uint8
                or not all(masks[key].any() for key in ("neck", "garment", "face", "hair"))
                or not all(np.any(masks[key] & (matte > 35)) for key in ("neck", "garment", "face", "hair"))
                or (masks["neck"] & (masks["face"] | masks["hair"] | masks["accessories"] | masks["garment"])).any()
                or (masks["collar"] & ~masks["garment"]).any()):
            raise ValueError("Automatic semantic planes are incomplete or inconsistent")
        limits = {"chin_y": image.height, "face_height": image.height,
                  "face_center_x": image.width, "face_width": image.width}
        if not all(isinstance(geometry.get(key), (int, float)) and 0 < geometry[key] < limit
                   for key, limit in limits.items()):
            raise ValueError("Automatic face geometry is incomplete")
        return masks, matte, geometry

    def verify_source(self, path, reference_sha256):
        from pipelines.studio_neck_compositing import StudioNeckPreflightReview

        try:
            if not reference_sha256:
                raise ValueError("Missing reference binding")
            with Image.open(path) as source:
                self._assess(source.convert("RGB"))
        except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError) as exc:
            raise StudioNeckPreflightReview("automatic_source_semantics_unverified") from exc

    def verify_canvas(self, source, reference_sha256):
        from pipelines.studio_neck_compositing import StudioNeckPreflightReview

        try:
            if not reference_sha256:
                raise ValueError("Missing reference binding")
            self._assess(source)
        except (ValueError, TypeError, AttributeError, KeyError, RuntimeError) as exc:
            raise StudioNeckPreflightReview("automatic_source_semantics_unverified") from exc

    def __call__(self, source, decoder):
        try:
            if source.size != decoder.size:
                return None
            src, src_matte, src_geometry = self._assess(source)
            dst, dst_matte, dst_geometry = self._assess(decoder)
            matrix = np.asarray(self.align(source, decoder), dtype=np.float64)
            if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
                return None
            scale_squared = np.linalg.det(matrix[:, :2])
            if (not .65 ** 2 <= scale_squared <= 1.65 ** 2
                    or not np.allclose(matrix[:, :2].T @ matrix[:, :2], np.eye(2) * scale_squared, atol=1e-5)):
                return None
            return _verified_planes(
                f"qualified automatic semantics {self.qualification}", sha256(source.tobytes()).hexdigest(),
                sha256(decoder.tobytes()).hexdigest(), matrix, src, dst, src_matte, dst_matte,
                src_geometry, dst_geometry,
            )
        except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError):
            return None
