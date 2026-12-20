# CPU runtime checks

Build with the pinned Windows tools from the repository root. The queue,
timing, memory and cache tests use synthetic data. Add `-DENGINE_ADMISSION=ON`
after running [the native text build](text.md) to exercise the real tokenizer.
Add `-DENGINE_REAL_CACHE=ON` for the [pinned checkpoint](../../tools/assets/README.md).
The configuration below includes both.

```powershell
cmake -S tests/runtime -B build/runtime -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres -DCMAKE_BUILD_TYPE=Release -DENGINE_ADMISSION=ON -DENGINE_REAL_CACHE=ON
cmake --build build/runtime
ctest --test-dir build/runtime -V
```

## Admission and capacity

One admission gate owns the active request until its callback returns.
Input is limited to 64 KiB before normalization. The separate 128 KiB
rendered limit includes 148 bytes of fixed single-user framing. The
tokenization allowance reserves 1 MiB plus 256 bytes per rendered byte for
normalization, token metadata and copies. This is a planning estimate.
The external tokenizer's allocator does not enforce a hard memory ceiling.
The rendered string is released before entering the generation callback.

Use a fixed pool for a set of live inputs. Charge resident model and
tokenizer storage plus the individually aligned capacities of **all** input
vectors at creation, including requests still waiting. Refresh the pool
before adding another set of inputs. The remaining system headroom estimate
already excludes this baseline. Each reservation claims the ID capacity
it uses and charges new allocations against the remaining budget. Active
claims include IDs, so adding them to the baseline would double count IDs.

A reservation must outlive the queue, cache, scratch and any staging
buffers. Keep the pool alive while any request uses it. The request planner
tries only the supplied list of chunk sizes and reports the chosen chunk.
Positions and the requested output count stay fixed.

## Cache and prefill

The contiguous FP16 cache has one slab for each combination of K or V, layer
and KV head. A position occupies 12,288 bytes across all 96 slabs. Only a
fully written interval can become visible. A fresh request receives a new
epoch even when the allocator returns the same address.

The cached path widens one layer of keys and values for CPU attention and
reserves one score per visible position. It applies rotation using the
absolute position and skips the final norm and output head on intermediate
chunks. The test compares every raw score against full recomputation for
a 17-token raw input and a 33-token single-user chat input. The test driver
commits prefill intervals synchronously. Cancellation races and retirement
with outstanding work require the separate session lifecycle checks.

## Generation commit · task 029

Run `ctest --test-dir build/runtime -V -R "^generation-"` after the build
above. The scripted test needs only a C++20 compiler and threads. The
checkpoint test requires `ENGINE_REAL_CACHE` and the pinned model.

One generation owns its prompt, reservation, cache and queue. A successful
`execute` returns a private interval. The owner must commit it or cancel the
request. Decoder, selection and byte conversion run outside the lock. Those
callbacks must leave publication to the owner. Keep the generation and pool
alive until any running call returns.

|Operation|Valid KV rows|Next input|Committed output|
|---|---:|---|---|
|Prefill 16|16|Last prompt ID|None|
|Prefill 1|17|A|A|
|Decode A|18|B|AB|
|Decode B|19|None|ABC and one length-limit event|

The scripted trace also runs with chunks of 1, 7 and 32. It checks the
epoch, operation number, interval and replay behavior. Failure after four
tentative layers preserves the 16 committed rows. A barrier holds selection
open during cancellation so the test never depends on a sleep.

The real checkpoint test compares all 151,936 scores with an uncached
forward pass on each of the same three prefixes. Decimal ID strings make
the output observable without introducing a tokenizer dependency. This
checks cached inference and event ordering. Text integration, session close
and backpressure need separate tests.

## Cancellation and retirement · task 031

Run `ctest --test-dir build/runtime -V -R "^(generation-lifecycle|lifecycle-allocation)$"`.
The lifecycle fixture uses scripted CPU work and C++20 latches. It needs
neither weights nor a tokenizer. The 30-second test timeout bounds deadlocks.
The ordering checks use explicit barriers, independent of wall time.

One `runtime::Lifecycle` owns the active request for a synchronous session.
Keep the session and pool alive until all calls return. A driver may borrow
the request only inside `run`, deliver one event at a time without reentering
delivery, and finish all request access before returning. Close and cancel may reenter.
Tickets can be copied. Only the matching request epoch can commit them.

|Ordering|Observable result|
|---|---|
|Cancel after selection and before publication|16 valid prompt rows remain. Neither a pending token nor output is published.|
|Cancel after A is handed off and B is queued|Two committed IDs, only A delivered, one cancellation terminal.|
|Cancel during private prefill|Resubmission reports busy and the pool stays charged until the driver exits. An old completion replayed twice cannot affect the next request.|
|Close during decode or inside an output callback|Close seals admission and requests cancellation. The owner releases the claim after the last call on the request returns. Later submissions to a closed slot return cancelled.|
|The length limit wins before close and delivery fails|The result retains the length limit. The caller sees output failure. The event is never retried.|

The request lives on the synchronous driver's stack. The slot borrows its
address under a lock until the driver returns or unwinds. The request is
destroyed before that lock is released, including on an exception. Allow
stack space for the inline queue with sixteen 4 KiB slots. Publication,
cancellation and claiming an event share the generation lock. A successful
pop transfers ownership of the event before invoking the sink. Neither lock
is held during decoder calls or client callbacks. The driver reads the
terminal status separately from any sink failure. The public session API
requires separate verification.

Check event counts, terminal reasons and delivery status outside the sink.
A sink exception counts as a delivery failure, so an assertion inside it
could mask a duplicated event. The isolated `lifecycle-allocation` executable
overrides scalar allocation only in its own process. It tests an over-cap
request before any queue-sized heap allocation and fails a 4 KiB event copy
after final commit. The original length limit must survive, the caller must
see output failure and the sink must receive zero calls.

## Slow and disconnected readers · task 032

Run `ctest --test-dir build/runtime -V -R "^output-pull$"`. To stress the
same orderings use `ctest --test-dir build/runtime -R "^output-pull$" --repeat until-fail:50 --output-on-failure`.
This test uses a scripted decoder and latches. It has a 30-second timeout.

One producer and one ordered reader can share the borrowed request. Call
`try_pull()` only when the writer is ready for another fragment. A successful
pull hands off an owned, numbered event. Only that value may travel to a
blocking writer. Keep at most one such write outstanding per reader. The
external owner pays for its string and must release it when the write ends.
Never pass a borrowed request to a writer that could outlive `run`.
`deliver_one` remains a synchronous helper for nonblocking sinks.

If `execute` returns no ticket with an idle, nonterminal request, wait for
a drain or cancellation before retrying. No CPU step starts without space
for its worst case. The sole active ticket holds the reservation through
commit or discard. The reader can only increase the available space.

|Before dispatch|Expected behavior|
|---|---|
|16 one-byte events|Pause even with unused byte capacity. Draining one allows one ordinary step.|
|65,280 of 65,536 bytes charged, 512 required|The credit check rejects a 256-byte deficit. The 4 KiB slots cannot represent this occupancy with a free slot. The live test reproduces the deficit with two 384-byte events and a 1,024-byte budget.|
|One free slot at the output limit or with UTF-8 carry|Wait for two slots so text or a replacement scalar and the terminal fit together.|
|More rendered bytes than reserved|Discard the private step and report output failure. No new ID or KV row becomes visible.|

`output::Credits` bounds the queued text and maximum rendered bytes per
selection. The defaults are 64 KiB and 4 KiB respectively. This CPU path
supports one text slot per selection. Include UTF-8 repair and carry in
the bound. The raw queue still supports multi-slot staging.

Drain through the terminal or disconnect before the driver returns.
`state().status` and the returned `Lifecycle::Result::terminal` retain the
first terminal reason, even after a pull or disconnect. `disconnect()`
suppresses unclaimed events, cancels unfinished generation and records a
separate delivery failure. A late external write cannot change a retired
request. The test holds A while the queue wraps, cancels or disconnects,
checks that the pool is free, and reuses the session before releasing A.

## Output and measurement

The output queue holds sixteen 4 KiB slots. It carries partial UTF-8 between
committed IDs, stages whole events before publication and tracks a single
terminal status. Cancellation discards queued bytes and any partial scalar.
[Client timing tests](../../benchmarks/events/README.md) use synthetic event
streams to exercise measurement errors and missed deadlines. They do not
measure inference throughput.
