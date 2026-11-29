# V13.3.19 architecture feasibility

The installed QwenImageEditPlusPipeline accepts source and garment images and generates a full draft via text and image conditioning. The custom edit-region arguments do not feed a native image mask to the pipeline. The latent keep callback is a separate trajectory control. A masked conditioning image can change the visual guide while still allowing changes throughout the decoded draft. True masked inpainting instead gives the model explicit edit support as part of generation. Exact final pixel ownership is a separate output constraint. Garment-specific virtual try-on adds clothing-reference and body-placement conditioning.

Two alternatives were screened using the publishers' documentation:

- FLUX.1 Fill dev is a mask-conditioned inpainting pipeline with a 12B transformer. Raw BF16 transformer weights alone imply about 24 GB before encoders and activation memory. The published local weights have a noncommercial model license. A supported 8 GB deployment, school plaid fidelity and identity preservation were not verified. [Publisher model card](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
- IDM-VTON conditions on garments and person geometry. Its official route uses an agnostic mask and DensePose, with additional local parsing and OpenPose checkpoints for the demo. Code and checkpoints are CC BY-NC-SA 4.0. The SDXL-based pipeline and auxiliary models have no demonstrated compatible 8 GB profile in this workspace. Uniform details and exact head preservation remain unverified. [Official repository and license](https://github.com/yisol/IDM-VTON#license)

Neither candidate is qualified for the commercial local workflow. No model was downloaded or run.
