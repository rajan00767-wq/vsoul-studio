# V13.3.44 Background Compositing Report

- **Root cause**: V13.3.43 used `white_master.png` (already composited against `(255, 255, 255)`) as the foreground RGB input and composited it a second time onto blue/custom backgrounds, producing white halos on partially transparent hair and shoulder pixels.
- **Pixel-level verification**: `alpha.png` is `uint16 (512, 400)` (`1..65535`), and `transparent_master.png` provides the unflattened foreground RGBA.
- **Fix**: Normalized `uint16` alpha via `alpha / 65535.0`, applied conditional DPRNet-512 to `transparent_master.png` foreground RGB before compositing, and composited **exactly once** onto white, blue, green, custom HEX, and transparent PNG.
