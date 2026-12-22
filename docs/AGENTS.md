# VSoul Studio development instructions

## Zero-cost commercial licensing

Apply this policy before adding, enabling, replacing, or distributing models or dependencies. Use only free, locally executable components with explicit commercial-use rights. Prefer Apache 2.0, MIT, and BSD. No paid APIs, subscriptions, royalties, license purchases, or mandatory cloud services.

Verify code, exact weight files and their provenance, pretrained checkpoints, encoders, decoders, parsers, pose and recognition models, transitive packages, and bundled runtimes separately. Record the version, file hash, official license, commercial rights, cost and status in MODEL_LICENSE_REGISTRY.md. A repository license alone is insufficient to approve a checkpoint. Missing, ambiguous, academic, evaluation, research or noncommercial terms block production. Existing components are subject to the same rules.

Production must run offline, including cold start with provisioned files. Review missing-weight and network fallbacks, notices and distribution obligations. Keep archived experimental evidence separate from production approval. Do not integrate any model until the license audit passes, and maintain the existing identity, pose, quality, and runtime requirements.
