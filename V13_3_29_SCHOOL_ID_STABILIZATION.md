# V13.3.29 School ID Card Delivery Stabilization

## Fresh photographic results

Two authorized development portraits ran through the actual FastAPI upload handler, Redis job store and sequential live review worker. The API ran in process against a dedicated loopback Redis instance. The full application server and its production queue were outside this check. Both portraits used the same checked uniform reference, seed 42, parser-free maskless flat-lay tops, 30 steps and guidance 1.5.

| Uploaded filename | Outcome | Try-on | Worker elapsed | Device peak | SFace diagnostic |
|---|---|---:|---:|---:|---:|
| `short_hair.png` | 384 × 480 px at 240 DPI, HEX `#E8F0F8`, review-required | 62.21 s | 87.77 s | 6,670 MiB | 0.969477 |
| `invalid_background.png` | Rejected at worker validation. No GPU process. The next job proceeded. | — | <0.01 s | — | — |
| `pink_bow.png` | Transparent review master. No cropped ID export. | 62.46 s | 85.64 s | 6,676 MiB | 0.993461 |

The boy retains a recognizable face, slight smile and hair silhouette. The new navy collar and checked fabric resemble the reference. The inner placket is irregular and the plaid bends at the shoulders. The school ID crop is a usable review candidate.

The pink bow and hair remain visible at review scale. The source face is only 66.63 effective pixels high, below the detail guard for the requested output. The transparent master also shows that the original pink skirt and handbag remain. The case stays in review. The blue-bow case remains rejected for changed bows and ties, source shoulder fabric leakage, and inaccurate garment geometry. FASHN's supported conditioning cannot independently protect hair accessories while replacing shoulder material. The small existing controls do not address that failure, so no blue-bow generation or tighter crop was run.

## Delivery and batch verification

`POST /api/uniform` accepts optional `school_id_profile` JSON for `fashn_live_review`. It controls pixel dimensions and aspect ratio, DPI, preferred headroom, upper-chest framing and mild lighting. The background form field accepts HEX and transparent PNG. The 35 × 45 mm at 300 DPI preset remains available. Existing requests retain their previous defaults. Framing constrains requested headroom and chest framing to the connected head envelope, with a review fallback when source detail or framing is inadequate.

Redis recorded three jobs in sequence with individual queued, processing and final states. Both GPU jobs preserved their uploaded filenames and identical uniform-reference hash. Each raw digest, generation claim, worker PID and WFP deny event matched. The export selector excluded both review-required candidates and the failed job. The existing ZIP path exported an approved-only synthetic fixture using its original filename stem. The real photographs stayed out of deliverable batch exports.

FASHN model loads were 7.27 and 7.43 s. Denoising took 61.46 and 61.89 s, and BiRefNet loads took 8.30 and 7.07 s. Matte inference was 0.99 and 0.96 s. Worker elapsed times include process launch, loading, inference and export. Each photo used its own offline process and reloaded models. Resident-model warm batch latency and reuse remain unverified.

## Pose and lighting

The school pose helper skips a confirmed frontal input, applies the existing expanded-canvas OpenCV rotation only when reliable eye and shoulder angles agree, and sends uncertain or out-of-plane evidence to review. The boy was visually frontal and entered FASHN unchanged. The expanded-canvas example uses the same real photograph with an imposed 4° roll and known matching shoulder tilt. No independently qualified mild out-of-plane student example was established. The live worker still uses review-required disposition. Uncalibrated landmark observations do not enable automatic rotation or out-of-plane correction.

The Qwen substantial-rotation experiment is closed. Scores of 0.737276, 0.723866 and 0.719693 accompanied visible identity changes. Neither repeat Qwen experiments nor generative lighting were run. Existing Qwen remains optional.

The opt-in deterministic lighting pass uses bounded luminance, contrast and sharpening changes and neutral-region white balance when supported. It weights changes by the existing matte. The boy's luminance offset was −0.52 and the pink-bow case's was −3.12 on the 8-bit scale. Both abstained on white balance. No facial smoothing or skin-specific enhancement was applied. Underexposure and overexposure bounds were covered by a focused regression test.

## Verification

Twenty-four focused regressions passed. Each dedicated worker returned Winsock denial 10013 and had a separately collected WFP Event 5157. Cleanup removed the temporary firewall rule. Elevated AuditPol readback confirmed the original No Auditing setting. Legacy defaults, frozen cases and historical artifacts were kept outside this run. The performance worktree was untouched. The photographs and Redis evidence are stored outside Git.
