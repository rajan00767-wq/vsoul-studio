# V13.3.15 neck continuity

The trial retains authentic source skin and draws additional support from the registered neck only. Support must be connected to source skin and fabric, valid in the warp, sufficiently opaque and outside face, hair, accessories and garment. The semantic neck can cross the face-box row within a bounded vertical neighbourhood. Above the raw candidate cut only explicit neck semantics are accepted.

The colour correction uses a normalized Gaussian estimate of source minus target RGB from the mutually opaque neck overlap. It applies a bounded low-frequency RGB correction to the target with high-frequency content retained. A short source fade uses only opaque target support close to the overlap. No synthesized skin or global blur is used. The comparison remains subject to visual rejection if lighting or texture at the source collar cut is discontinuous.

The exported transition map contains zero nonzero fade samples in this portrait. The colour fit alone leaves the V-shaped edge visible. The trial is rejected for neck continuity. A valid texture-preserving transition across that particular source boundary was not demonstrated.
