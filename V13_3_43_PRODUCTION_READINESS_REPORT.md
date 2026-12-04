# V13.3.43 Production Readiness Report

- **Performance (isolated Windows CPU, resident interpreter, cohort=9, enhanced=2)**:
  - Cold model load: `210.5 ms`
  - Complete enhancement stage median: `616.6 ms` | p95: `687.9 ms` | max: `695.8 ms`
  - Peak working set: `560.8 MB`
- **Production targets**: `< 60 s` per photograph on production GPU server; `3,000` photographs in 4 hours (`750/hr`).
- **Decision**: Retain `DPRNet_512.tflite` with low-frequency Lab detail/color protection (`ls=0.25` conservative / `ls=0.50` moderate, `chroma_blend=0.15`) as the **conditional exposure enhancement component** behind an explicit feature flag. Production defaults remain unchanged.
