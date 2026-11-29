# V13.3.14 runtime

On the local Windows replay, the control compositor took 7.042 s including target parser loading. The warm control took 4.377 s. The opt-in warm compositor took 4.220 s in this single sequential replay. Both warm runs had cached target segmentation and still performed landmark registration and artifact writes.

The values are end-to-end compositor timings for one archived candidate. They do not isolate the new CPU mask operations and do not establish a speedup, a latency distribution, peak GPU memory or the one-second accessory-stage target. The option adds no model calls or Qwen generation. Reused source labels arrive from the orchestrator and the already parsed target labels supply neck support. No performance-worktree changes occurred.
