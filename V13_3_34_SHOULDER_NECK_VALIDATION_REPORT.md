# V13.3.34 Shoulder and Neck Validation

## Stage attribution

The evidence compares each complete source, exact checked flat-lay reference, raw FASHN output, registered BiRefNet alpha and composite. Local views use the same raw coordinates in the matte and composite. The source views use relative face-box coordinates for inspection and are not a registration or a skin mask. The unframed raw photographs govern the quality decision.

| Case | Observed in raw generation | Matte and composite finding |
|---|---|---|
| Short-haired boy | Slight blue interruption near the lower open collar, irregular placket and bent shoulder checks. The source and generated neck look recognizable. The blue interruption is visible before export. Its source-clothing provenance is unverified. | The composite preserves these details. There is no demonstrated matte-created neck hole. |
| 18650, yellow braid ties | Both yellow ties are already gone. The left collar and adjacent braid create uneven contact and the checks deform under the braids. | Replacing the backdrop leaves those defects in place. It cannot explain the lost ties. |
| Earrings and tie | The original tie is removed. The shirt visibly fits around the neck and hair; there are local checks and placket wrinkles below the collar. Neither shoulder is detached in the inspected front view. | The composite preserves the same neckline. Fine strand contrast changes against the selected background. |
| 84467, glasses sanity check | The narrow, smooth neck and deep asymmetric collar opening are already visible in raw FASHN. The source is a soft scan and is not a qualified Phase 1 input. | The neckline persists after background replacement. A background mask cannot validate the anatomy. |

Within the illustrative collar rectangles, 83.4% to 96.4% of pixels have foreground alpha at least 0.98. Three rectangles have no exact zero-alpha pixels. The boy's rectangle has about 0.47% zero-alpha pixels and includes some backdrop. These measurements support stage attribution only. They do not identify neck skin, hair or fabric ownership. The source-to-target anatomy needed to prove where new fabric should cover skin is still missing.

## Protected anatomy and review

YuNet provides face count and landmarks, SFace provides a diagnostic similarity, DWPose provides body or shoulder observations and BiRefNet provides foreground opacity. None of them independently identifies protected exposed skin, target collar coverage, plaid, a badge, or a ribbon. No broad source RGB overlay, hard restoration, neck reconstruction, or rectangular chest repair is justified by this evidence.

The Phase 1 route policy requires a usable face and explicit identity, neck, shoulder and accessory findings before it can offer uniform refinement. Broken anatomy is blocked separately from minor fitting. Uncertain ownership returns review-required. These semantic findings are manually reviewed. The geometry and matte diagnostics do not certify garment fitting.
