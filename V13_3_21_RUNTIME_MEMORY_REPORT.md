# V13.3.21 runtime and memory

Archived F0 model loading was 7.54 seconds, cold try-on 62.75 seconds, warm try-on 62.44 seconds, device sample peak 6,358 MiB, with no OOM observed. DWPose took 0.706 seconds cold and 0.050 seconds warm; two parser calls took 0.176 seconds cold and 0.122 seconds warm in total. The earlier pose-control scoring took about 5.55 seconds for multiple frames and is not one-image pipeline timing.

Parser adapter, pose correction, enhancement, background matting and final framing were not timed for a cleared route. No complete production processing time was measured. The archived standalone warm try-on already exceeds the complete under-60-second target. The 30-step configuration was not changed.
