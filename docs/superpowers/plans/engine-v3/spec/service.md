# Keep batch throughput subordinate to deadlines

**Before admission.** Bound the decoded input size, raw bytes, queued work, queue residence and per-client outstanding bytes. Start with one active sequence and eight waiting. Waiters own no KV. Price work by prompt tokens, requested output, active KV reads and temporary storage. Send a refusal with an explicit reason before allocating anything scarce. Check a shared prefix only inside the same tenant and model generation.

**At each scheduling boundary**

1. Retire completions, account for cancelled work still using memory, and update output credits. A blocked reader loses its dispatch slot until the sink drains or the deadline expires. It retains its pages until safe retirement.
2. For each live stream compute the nearest first-text, next-visible-gap or terminal deadline. Include committed but undelivered text and observed flush cost. Track TPOT from the first delivered ID and the remaining allowance. Predict the critical path from joint measurements under the actual batch shape.
3. Order due streams by earliest deadline, then admission order. Choose a compatible decode batch. Bound sequence count, total attended positions, selected logits, page reads, token work and declared scratch independently. Only pack a prompt chunk if its measured blocking time fits all remaining slack including delivery and a frozen uncertainty margin.
4. Start with a proposed limit of eight bypasses or half the TTFT allowance for a waiting prompt, whichever is earlier. At that threshold reserve the earliest feasible chunk or expire the request with its actual reason. Pause new admissions under persistent negative slack. Count every miss. Never erase a slow request to improve a percentile.

**Adversarial schedule.** One decode must flush in 8 ms. The next chunk occupies the device for 7 ms, decode requires 2 ms and flush requires 1 ms. Launching the chunk first misses by at least 2 ms. Schedule decode first. If no candidate fits, log predicted lateness and stop increasing the batch. Run this case with a slow writer and a full diagnostics ring. Cancellation of a middle lane leaves every other lane's positions, output and sampler independent.

Batch descriptors map explicit request IDs to lanes. Use a private write interval, mask and random cursor for each lane. Inactive lanes contribute neutral values to reductions and cannot address unowned pages. Cap prefix-cache space separately. Copy a shared partial tail before any mutation or keep partial tails private. [27, 29, 37]
