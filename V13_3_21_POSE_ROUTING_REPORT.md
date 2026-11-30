# V13.3.21 pose routing

Route A skips correction when measured angles are acceptable, with missing gaze or torso evidence still preventing final acceptance. Route B performs isolated in-plane roll correction by deterministic OpenCV, with renewed pose and identity checks before acceptance. Route C abstains for out-of-plane head or torso angles or contradictory evidence. A Qwen callback requires a separately validated pose-only path and a permitted identity model. No such pair is available. Keep existing numerical and visual quality checks, no automatic pitch correction, and no additional diffusion stage.

The new helper and synthetic tests establish measurement and abstention behavior without using any trained weights. The previous runtime router remains experimental and is not connected to production.
