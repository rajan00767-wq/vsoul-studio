# Linux GPU production admission requirements

Status: future release requirements. No production implementation or deployment is authorized in the current photographic stabilization phase.

## Deployment approval

Production will use a Linux GPU deployment on an approved provider, potentially RunPod Secure Cloud or AWS, with an NVIDIA data center GPU and a supported Linux driver. The Windows RTX 5050 evaluation is development evidence only. Choose the exact provider offering, region, GPU, OS/container image and driver before production approval. Verify the applicable model and runtime terms for the actual commercial service and provider configuration. Review any software distribution obligations separately.

An approved release binds the immutable application/container digest, model weights and configurations by SHA-256, native and Python dependencies, supported GPU and driver configuration, and applicable local and hosted usage rights. A production evidence bundle includes verified provenance, notices, actual loader/dependency evidence, offline model provisioning, and product acceptance results. Production approval is reusable across identical deployments. Reassess changes outside the recorded configuration before enabling them.

## Admitted model storage

Configure an explicit, admitted model storage directory or persistent volume for each approved Linux deployment. Bind the mount and the files it serves to the release record, and verify their resolved paths and digests at worker startup. Identical GPU workers should share an admitted read-only model volume or equivalent storage where the provider supports it. Package-root containment, write isolation, and artifact integrity still apply. A separate model copy per worker is unnecessary when the approved deployment provides shared storage.

## Worker startup and Redis

Every worker verifies its deployment against the approved release record before advertising readiness or claiming Redis work. Verification must fail closed on absent, mismatched, withdrawn, or unapproved artifacts or on an unsupported host configuration. Cold starts load admitted local artifacts and block remote model fallback. Limit network access to the application’s required service endpoints through deployment policy.

Normal jobs and restarts on an unchanged approved runtime need no administrator interaction, repeated licensing decision, or single-use qualification authorization. Linux production does not inherit Windows scheduled-task, firewall, limited-token, or local experiment authorization procedures. The release-level decision enables runtime startup. It does not approve individual photographs.

Use the existing Redis queue to serve multiple workers verified against the same approved release. Validate atomic job claims, ownership, idempotent writes, cancellation and recovery across concurrent workers before production. Retain approved-only delivery and an explicit photographic approval step for each candidate. Review, rejected and cancelled results stay outside customer downloads and archives. Any eventual multiworker changes must enforce these conditions through the application's normal entry points.

## Current milestone

Complete the Windows load-only verification under its existing authorization. Qualify the higher-resolution portrait configuration in the existing private single-use workflow only after local runtime admission and the separate photograph authorization are in place. Production readiness is a separate decision.
