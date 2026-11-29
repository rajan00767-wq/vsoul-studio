# V13.3.16 source-first architecture

V13.3.15 independently feathered source skin and source hair over a registered target plate. V13.3.16 forms one source RGB layer and one source matte for face, ears, hair, accessories and exposed authentic neck. Fabric may occlude neck where the registered fabric is sufficiently opaque. A target warp hole never removes original face or hair. The target plate and source layer are combined with Porter-Duff over before applying the background once. Exterior colour unmixing is restricted to translucent hair with measured source backdrop support.

The compositor branch is opt-in with v13_3_16_source_first=True, defaults off and triggers mandatory review. The offline replay uses cached semantics and the same transfer module. The archived V13.3.15 image is the A control. B uses the initial garment registration and source pixels only. C applies a bounded local target collar fit and conditionally adds supported target skin. Neither B nor C is accepted.
