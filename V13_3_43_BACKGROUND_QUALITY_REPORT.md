# V13.3.43 Background Quality Report

- **Matting & alpha**: Retained BiRefNet HR and registered `alpha.png` / transparent foreground alpha bytes unchanged.
- **Foreground-only enhancement**: Applied RGB enhancement only inside the supported foreground (`a_f * enhanced + (1 - a_f) * original`) to avoid amplifying background contamination around partially transparent hair and accessory boundaries.
- **Backgrounds**: Verified white, blue, and custom background consistency without modifying configured background colors or eroding/blurring the matte.
