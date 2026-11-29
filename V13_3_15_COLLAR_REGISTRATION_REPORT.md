# V13.3.15 collar registration

Similarity registration is derived from face landmarks. On the archived case it uses three inliers, scale 1.364 and translations -138.4, -57.9 px. The source face-box bottom is (400.5, 621); the transformed target face-box bottom is (403.6, 640.6). The resulting offset explains why raw face-box clipping can truncate neck semantics. Face-box bottoms are not independent anatomical jaw points.

The registered fabric reaches 30% of the central source corridor at row 814 in the semantic map. The legacy validator reports 0.029 face heights by looking for a row with less than 30% skin-like RGB. That rule can fire at a skin mask discontinuity or poor colour correspondence before it reaches fabric. Keep this failure and report the semantic boundary separately. The replay did not establish reliable paired shoulder and neck control points for a second warp. The garment design and warp were preserved and this collar is unapproved.
