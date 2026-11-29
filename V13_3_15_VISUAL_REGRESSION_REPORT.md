# V13.3.15 visual regression

Compare the source, generated candidate, production RGB, V13.3.14 control and V13.3.15 trial in the neck/collar and face-edge strips. Review the two side gaps independently of the central-gap count. Use the registered collar contact and chin anchors, source/target neck coverage, overlap, transition, background contribution, and RGB difference. The original production composite is checked pixel-for-pixel.

The expanded validation matrix remains pending. It requires authorized portraits spanning the requested collar shapes, ties, different neck lengths, crossed hair and verified accessory positives and negatives. The protected cases were not executed in this checkpoint. No frozen annotations changed.

The final visual review rejects the V-shaped transition, dark seams down the sides of the neck, remaining blue next to the jaw, light outer hair fringe and the source shoulder fragment. The existing foreground alpha-hole, collar and accessory gates all fail. Face similarity is 0.9980 on the archived replay. The targeted suite produced 80 passes and one failure in test_strict_flat_background_keeps_blue_clothing_and_pale_accessory. That test and the Qwen background helper it exercises are byte-identical to the previous checkpoint. PA_04 baseline and raw P2 mask files still match their recorded SHA-256 hashes.
