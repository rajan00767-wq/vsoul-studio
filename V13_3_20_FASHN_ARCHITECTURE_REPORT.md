# V13.3.20 FASHN architecture

The audited upstream revision is 7c0f10af3f91ad4048fe9729c470a13ef905d25a. The publisher describes a 972M-parameter MMDiT, 12×12 pixel patches, a 576×864 internal canvas, and approximately 8 GB inference memory. The pinned sampler initializes three-channel pixel noise, updates the image directly, converts it to RGB and unpads it. There is no VAE in that path. Size after unpadding depends on input aspect ratio. [Model card](https://huggingface.co/fashn-ai/fashn-vton-1.5) [Pinned inference code](https://github.com/fashn-AI/fashn-vton-1.5/blob/7c0f10af3f91ad4048fe9729c470a13ef905d25a/src/fashn_vton/pipeline.py)

The public method accepts person, garment and category. A flat-lay reference uses dummy garment pose. DWPose derives person pose from the input photo. There is no independent target pose parameter in the public API. The source pose conditions generation and does not guarantee pose retention. Both inputs are parsed even in segmentation-free mode. The entire output is generated, so neither protected head pixels nor collars, accessories, plaid or body geometry are guaranteed.

The proposed initial settings are tops, flat-lay, seed 42, one image, 30 steps, CFG 1.5 and segmentation-free mode. The garment is the exact archived navy plaid reference. The run is local and the raw output bypasses all existing pixel and neck repairs.

The local main checkpoint header contains 971,814,240 tensor values and its SHA-256 matches the official Hub download metadata. The measured local raw output is 576×737 after unpadding. Segmentation-free mode preserved the original head orientation on this portrait within 0.23° per measured axis. It also preserved its non-frontal pitch under the experimental band.
