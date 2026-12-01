# V13.3.36 Background Edge Validation

The boy's archived raw RGB and registered 16-bit BiRefNet matte were reused. The raw hair boundary mixes dark hair with the bright original background. The matte includes partially opaque pixels in the same area. Compositing those RGB values over blue can retain a light rim even before final resizing. Saturated blue makes it easier to see than white or the pale custom background. The comparison keeps alpha and compositing fixed to isolate a conservative RGB-only trial. Alpha uncertainty remains at the silhouette.

The RGB trial required a nearby opaque foreground sample, a nearby clear bright background sample, and agreement with their alpha-weighted mixture. It selected 205 uncertain pixels. Compared with the previous method, 371 foreground RGB pixels differed because both methods selected different boundary pixels. Fully opaque foreground and alpha values were preserved. At raw coordinate (241, 17), alpha was 52,112/65,535 and raw RGB was (82, 80, 78). The blue composite changed from (65, 80, 96) to (42, 57, 73). Edge close-ups show that some narrow fringe persists. The trial remains experimental pending examples with fine hair, earrings and ribbons.

The existing 384 × 480 crop was compared with a wider crop using the same registered raw support. Crop bounds in raw coordinates changed from [78, -13, 419, 413] to [64, -16, 432, 444]. The wider crop adds upper-chest visibility and balances the shoulders. Pixels above the raw frame are filled with the configured solid background, and the crop stays within the existing shoulder support at the sides and bottom. White, blue and custom #E8F0F8 review previews retain casual_shirt.png, 384 × 480 and 240 DPI. The cached tool accepts configurable size and DPI and abstains when its framing gate fails.

The cached comparison above performed neither Qwen nor BiRefNet inference. The previews are review required and are excluded from approved-only delivery.

## Fresh raw finishing

The isolated BiRefNet worker loaded the admitted model once in 20.33 seconds and completed all three paired comparisons in 31.80 seconds total. CUDA peak allocated and reserved memory were 3,208.60 and 4,400.00 MiB. The fresh finishing did not run Qwen. Each method shared the same per-image matte and compared white, blue and custom #E8F0F8 backgrounds.

| Fresh source | Selected RGB pixels | Notes and disposition |
|---|---:|---|
| Earrings | 91 | Both earrings and the visible hair strands remain in both finishes. The change is localized and blue still reveals a faint fringe. The effective source face height of 144 px falls below the configured crop gate. Retain full masters and edge panels. |
| Braids | 48 | The experimental correction selected no pixels in the reviewed yellow ties or lower braids. These details sit over opaque garment in the alpha. The proposed crop ends at raw y=385 and would cut off braid hair still visible near y=505. Retain full masters and edge panels. |
| Boy | 188 | The blue comparison still shows a faint bright contour near the crown. Differences between methods are small at school ID scale. The wider crop [53, -28, 447, 464] retains the crown and shows more upper chest, with both shoulders connected. White, blue and custom previews passed technical export verification at 384 × 480 and 240 DPI. |

The trial preserves alpha and fully opaque detail. It is retained as a comparison because visual edge gains remain limited and some halos persist. All final previews and full masters remain review required.
