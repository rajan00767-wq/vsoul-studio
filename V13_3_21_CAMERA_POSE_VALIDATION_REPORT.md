# V13.3.21 camera pose validation

The archived source head estimates are yaw 1.25°, pitch −7.13°, and roll −1.29°. F0 reports 1.32°, −7.35°, and −1.50°, with 2D shoulder tilt moving from −0.94° to 0.53°. These are historical estimates using the research-only landmark pack or the pose bundle. No restricted model was rerun. The archived subject remains outside the experimental 5° pitch band, and a single landmark estimate cannot by itself establish a need to re-render the portrait.

The experimental evidence helper reports iris position projected on a measured eye-corner axis and keeps missing evidence unknown. That position is a normalized geometric fraction. It is not calibrated gaze direction. Torso yaw is separately unobserved. Existing archived face and hair geometry permits a centering and headroom proxy without running a new model. It does not certify a passport crop. An iris estimate requires observed iris landmarks and independent validation across occlusion, eyewear and low confidence.

Google documents a 478-landmark Face Landmarker task and a bundled detector, mesh and blendshape model. The SDK is Apache-2.0. A commercial grant covering the exact v1 bundle and its embedded models was not established. The candidate remains uninstalled and local runtime was not tested. [Official model documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker#models)

The archived 800×1024 face-box proxy yields horizontal offset +0.063% of width and vertical offset −14.70% of height from the center. The earliest cached hair pixel leaves approximately 0.68% image headroom. These are archive geometry diagnostics with no calibrated iris or torso confidence.
