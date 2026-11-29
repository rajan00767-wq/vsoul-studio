# V13.3.13 wedge boundary audit

The existing provisional labels were frozen. The 341 scored pixels in
the wedge retain majority source weight from the joint layer. There is
zero visible-skin layer contribution in the set. The joint weight
averages 93.90%, versus 6.08% registered garment and about 0.02%
background. Hair owns 322 pixels and accessory owns 19.

The source and rendered crops place the 322-pixel component along the
continuous braid edge. Within it, 316 dual-parser hair pixels form one
connected component. Their median source RGB is (50, 30, 23) and their
median local gradient magnitude is 41.88. The accepted provisional
skin label disagrees with both semantic hair support and this visible
texture/continuity. This is evidence against treating the score as
341 verified skin-contamination pixels. No annotation was changed.

Eight of the smaller non-hair samples favor the source-adaptive skin
appearance distribution. They have median RGB (195, 138, 108.5), form
two components of size six and two, and are 22–26 pixels from the
semantic head/neck mask. Both parsers put them outside classified skin.
They lie near retained floral material. Color provides a plausible skin
hypothesis, but these components have no supported skin boundary path
and do not establish that more genuine ribbon can be removed safely.

The final experiment therefore keeps all wedge ownership and alpha intact.
The report retains 341 as the original evaluation score. The exported
source crop, texture, parser masks, attribution arrays and overlays permit
independent review of the disputed region without treating the score as
a removal mask. The visible edge and skin-like specks remain unresolved.
