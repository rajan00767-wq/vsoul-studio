# V13.3.16 production readiness

Retain current production defaults. Both experimental source-first arms fail visual acceptance. No frozen portrait, previous control or performance worktree was modified. The new branch requires review even if an existing validator passes it.

The installed Diffusers QwenImageEditPlusPipeline call has image conditioning, token masks for text embeddings and a latent callback. Its API has no mask_image input. The application's GGUF wrapper has separate custom latent protection. It encodes the source, builds a packed-token mask from the edit/protect maps, and restores corresponding source latents at each denoising step. This is source-guided latent conditioning, not strict pixel-space inpainting or guaranteed retention through VAE decoding. The production source-guided comparison uses the archived input images and prompt, four steps, seed 42, and varies latent protection from off to hard in one isolated run.
