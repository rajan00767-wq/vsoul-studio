# V13.3.13 experimental hair-layer ownership

The opt-in Configuration H compositor now resolves contested hair, accessory,
garment and skin claims before assembling protected source alpha. It uses
existing SCHP, BiSeNet and BiRefNet outputs and unmodified source RGB. The
production path continues to leave the experiment disabled.

Dual-parser hair support and a robust, source-derived Lab distribution protect
hair, including fine structures backed by both parsers. A local boundary check
uses edge proximity and appearance agreement with nearby confirmed garment.
Independent ownership allows established hair to win over an accessory claim,
and allows a contested hair pixel to transfer to accessory ownership when an
independent proposal supports it. Ambiguous portions retain existing source
ownership. No annotation or fixed portrait color enters inference.

A fully cloth-labelled accessory proposal can be rejected when its boundary
continues into confirmed garment or its spatial pattern matches two displaced
patches of confirmed garment. This resolves the checked-garment fixture after
accessory discovery while preserving the separate checked-bow and floral-bow
fixtures. The older discovery-only checks still detect 870 leaked pixels when
they bypass the new experimental ownership stage.

The skin rule uses a source-adaptive skin distribution and semantic or local
anatomical support within the replacement garment. After feathering, the
rejection mask zeros both the joint and visible-skin alphas, so a rejected pixel
cannot come back from either layer. The existing Porter-Duff coverage code is
called unchanged. Arm D retains baseline source alpha wherever the ownership
change has no effect on the blur neighborhood. Both C and D preserved identical
RGB inside the baseline face mask.

The correction is partial on PA_04. A portion of the wedge and detached floral
fabric remains, and the bow photographs show additional missing ribbon fabric.
This evidence is suitable for independent review of the experiment. The
photographic tradeoff and quantitative comparison are in the ablation report.
