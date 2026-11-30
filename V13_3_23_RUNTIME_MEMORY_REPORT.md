# V13.3.23 Runtime and memory

| Measurement | Result |
|---|---:|
| CPU model admission and construction | 232.7 ms |
| CPU first detection, alignment and embedding | 95.7 ms |
| CPU warm median, five repetitions | 42.2 ms |
| CPU warm maximum, five repetitions | 45.2 ms |
| Archived F0 try-on cold / warm | 62.75 s / 62.44 s |
| Archived F0 PyTorch peak allocated / reserved | 3,727.79 / 5,206 MiB |
| Archived F0 sampled device peak | 6,358 MiB |

CPU inference numbers exclude image decode and export and use OpenCV 4.14.0. The historical F0 figures include the older parser-using stack. No fresh FASHN or matte timing, peak VRAM, observed model residency, or native outbound connection log is available.
