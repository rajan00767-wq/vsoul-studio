# V13.3.31 Identity-Preserving School ID Quality

## Sunlight correction

Two OpenCV methods ran on the same authorized sunlight portrait, verified against the V13.3.30 intake hash. Both estimate low-frequency luminance with bilateral filtering in a feathered face region. The second combines local and broader illumination estimates. Both apply an equal bounded increase to the three RGB channels, preserving channel differences and original geometry. Neither creates newly clipped pixels.

| Method | Cheek luminance gap, 8-bit | Diagnostic SFace | Processing time | Decision |
|---|---:|---:|---:|---|
| Original | 111 | — | — | Hard facial shadow |
| Edge-aware lift | 93 | 0.979690 | 31.13 ms CPU median | Review-required |
| Multi-scale lift | 87 | 0.968306 | 42.42 ms CPU median | Review-required |
| Prior Qwen lighting | — | 0.687335 | 161.37 s end to end | Rejected for identity changes |

The deterministic results preserve the expression, facial contours and visible skin texture. The shadow edge across the face and neck remains conspicuous. The local cheek measurement describes this photograph and does not measure illumination quality across a cohort. No loss from clipped highlights or severe underexposure was recovered. Neither method became a delivery default.

## Explicit review and approved export

The checklist records identity, uniform, collar and placket, original clothing, hair and accessories, lighting, pose, background, framing and source resolution. Pending or failed findings block the operator transition. The approved file is bound to its exact SHA-256. Diagnostic identity scores have no role in approval.

The user explicitly approved the V13.3.30 short-haired-boy photo for this export check after disclosure of minor inner-placket and shoulder-plaid defects. The white-ribbon candidate retains unresolved collar, ribbon and framing findings and remains review-required. Both original job receipts were restored to dedicated development Redis without changing historical evidence. The actual FastAPI export route first returned 404 for the review-only set. After recording approval for the boy, the same request returned a ZIP containing exactly `short_hair.png`. The archived bytes match the reviewed 384 × 480 px, 240 DPI candidate. This verifies export for the expressly approved photograph.

## Uniform, pose and resident worker

The blue-bow case remains review-required. The existing FASHN controls do not isolate the original shoulder fabric from attached accessories. The prior reference-conditioned Qwen edit recovered the blue appearance but reshaped the accessories and reproduced the old badge. No admitted component provides verified independent badge and fabric ownership in this case. No new generation or crop was justified. The archived four-panel comparison is in the evidence.

Existing expanded-canvas in-plane correction is preserved. No independently qualified mild out-of-plane student input was established for a new test. The authorized sunlight portrait was used for lighting only.

The resident path and all 30 FASHN steps remain intact. V13.3.30 measured 66.18 s for the verified warm worker run. V13.3.31 did not rerun GPU inference. A focused failure-injection test verified retirement of a failed resident host, creation of a fresh host on the next job and clean close. The live export verification server also shut down cleanly.

## Verification

Twenty-seven focused tests passed. The V13.3.30 blue-bow WFP deny event was collected as record 4616145 for PID 28596. The existing scoped Cleanup removed the outbound rule. An independent elevated AuditPol read confirmed the original Filtering Platform Connection setting was restored to No Auditing. Protected cases and the separate performance worktree were left untouched.
