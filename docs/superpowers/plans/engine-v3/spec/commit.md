# Who can publish or reclaim a token?

A cancelled request can still own a live GPU buffer. Give publication and reclamation different conditions. Use one commit owner per request even when many devices contribute.

For tasks 029, 031 and 032, read only the matching task key in [the generation cases](../fixtures/generation.json). These are proposed control traces. They carry no execution result.

|State|Only permitted transition|Evidence to retain|
|---|---|---|
|Waiting|Accept into a bounded queue. Expire or reject without holding KV credits.|Submitted time, deadline, terminal reason and no page ownership.|
|Reserved|Acquire every owner’s credits plus output space and a descriptor. Roll back on any refusal.|Old length, exact write interval, epoch, plan generation, step and unique lease IDs.|
|Running|Read the committed prefix. Write only private ranges. Never reuse a mutable graph descriptor.|One completion per owner on its actual stream. Ignore duplicates and stale generations.|
|Ready|Recheck the epoch and step under the commit lock. A cancellation that won first discards the step.|All owners succeeded. Verify enough output space for the whole result, including a speculative burst.|
|Committed|Atomically advance valid length, pending ID, sampler cursor and sequence number. Enqueue immutable output.|One ordered event or terminal status. A disconnect can suppress queued bytes. Already delivered bytes stand.|
|Retiring|Wait for the last device reader, transport and writer. A timeout can trigger teardown, never unsafe reuse.|Return credits once. On lost device retire the entire affected generation and rebuild it.|

## A concrete race to replay
Delay the GPU completion for request 9, epoch 41. Cancel it, then submit request 9 at epoch 42. The new request may use different storage or wait. Deliver the old completion twice after the new request begins. Neither event can advance epoch 42 or return its credits.

> **Distributed failure rule**  
> One leader publishes only after all required acknowledgments. If it dies after a decision but before delivery is known, end the affected stream as indeterminate and rebuild the group. No transparent retry and no exactly-once network delivery claim.
