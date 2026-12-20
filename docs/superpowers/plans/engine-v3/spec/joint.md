# Verify sequences, including rejected drafts

Use a fixed target policy at every prefix. Apply invalid-ID masks, temperature, stable top-k, then top-p over the renormalized mass. Order ties by token ID. Freeze whether the crossing token is included, the uniform draw interval, zero-mass handling, and FP precision. Start with inclusive crossing and draws in [0, 1). Reject invalid parameters. Use greedy decoding explicitly for temperature zero. Record the actual filtered proposal probabilities including deterministic prompt lookup.

Keep independent per-request streams for proposal, acceptance and target draws. Domain-separate by model role, request seed, committed step, candidate position and draw type. Freeze counters for replay. Discard private state on cancellation. A rejected proposal that yields a replacement consumes the committed round once. Replay with permuted batch order and a cancelled neighbor.

|Path|AA|AB|BA|BB|
|---|---|---|---|---|
|Target|0.45|0.05|0.05|0.45|
|Broken independent draw|0.25|0.25|0.25|0.25|

Choose A or B uniformly first, then repeat the first token with probability 0.9. Both marginal tests pass for the broken implementation. Total variation over paths is 0.4. Enumerate draft, acceptance, residual, bonus and cap branches in FP64. For this small enumeration propose absolute path error at most 1e-12 and unit total mass within 1e-12. Recheck normalization after each prefix.

Repeat with a uniform draft and then a deterministic A draft. Treat B as a terminal ID in another run. Expected paths are immediate stop with probability 0.5, A then stop with 0.05, or AA with 0.45. Never reveal a stop or produce a bonus after one. Count a replaced stop exactly once. Never divide by a zero draft mass. Use the target-only path as a separately implemented control. [30]
