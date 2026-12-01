# V13.3.41 two-pass photographic feasibility

The experiment compares single-image enhancement followed, if qualified, by the existing garment-only route. Qualification requires a meaningful lighting or clarity improvement while preserving facial geometry, complexion, expression, texture, accessories, clothing, background and pose. The archived V13.3.37 uniform-only runs and review previews are the garment controls. Production defaults remain unchanged.

## Decision

Two fresh enhancement generations ran. Zero qualified for uniform replacement. The underexposed portrait gained brightness but changed glasses, collar and facial details. The flat-light portrait changed mouth shape, expression, moustache and texture. Stop independent Qwen enhancement prompt experiments for this cycle and retain the existing garment-only route.

No second-pass or new BiRefNet and framing runs were warranted. Consequently, there are no fresh two-pass final photographs, second-pass runtime, matting time or end-to-end two-pass measurements. The ZIP includes historical white, blue, green and custom school ID review previews as controls. No output gained operator approval. The direct uniform controls took 235.15 s and 233.47 s measured locally for `68226.png` and `9.jpeg`, respectively. These separate runs do not measure the latency or memory of a two-pass pipeline.

## Dedicated enhancement feasibility

The open requirement is to lift mild underexposure and improve flat lighting while retaining fine facial detail, complexion, glasses and facial hair. Retinexformer with the authors' `LOL_v1.pth` is a candidate for a separately approved bench test. The authors publish the code under MIT and list the exact 6.48 MB checkpoint separately. Their weights repository provides no explicit commercial license declaration for that checkpoint. Commercial admission remains blocked pending an explicit grant that covers the checkpoint and review of its active dependencies. This round did not download or run it. [Official code license](https://github.com/caiyuanhao1998/Retinexformer/blob/master/LICENSE.txt) · [Official checkpoint listing](https://huggingface.co/CaiYuanhao/Retinexformer/tree/main) · [Authors' ICCV paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Retinexformer_One-stage_Retinex-based_Transformer_for_Low-light_Image_Enhancement_ICCV_2023_paper.pdf)

If admitted, benchmark it offline against the bounded OpenCV control at a 512-pixel long edge. A provisional development budget is 0.5–2 GiB incremental GPU memory and sub-second warm execution. These are planning estimates. Activations and the deployment runtime determine actual device usage. Retinex enhancement can shift complexion, lift noise, clip highlights or produce halos. Compare eye-aligned detail, skin tone, glasses edges and exposure against exact originals before testing any effect on uniform generation.

Production latency and throughput require actual server measurement.
