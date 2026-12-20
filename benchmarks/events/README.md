# Client timing events

Use one client-side `inference::timing::Clock` for all scheduled arrivals,
submissions, commits, deliveries and terminal events in a run. Save times as
nanoseconds relative to a common run origin. Keep host and device spans
separate. No clock synchronization across machines is assumed.

The event key is `(run, request, sequence)`. Assign a distinct anonymous
request ID to every offer. Assign sequence numbers starting at zero **before**
delivery to the sink. Serialize calls for each request. Equal timestamps
are valid. A gap, duplicate, time reversal or explicit `dropped_required()`
invalidates that request's measurement. An open trial also rejects a missing
request, unfinished stream or submission lag beyond the declared allowance.

|Kind|Code|Meaning|
|---|---:|---|
|submit|1|Actual submission, with scheduled arrival in the request identity|
|first_commit|2|First committed token ID, recorded independently of visible text|
|fragment|3|Count of newly delivered IDs and bytes, sharing one client timestamp|
|terminal|4|Final emitted ID count and reason, including timeout or rejection|

`Sink` retains the ordered IDs and delivered bytes. Each fragment consumes
the next recorded count of each. A fragment can carry IDs before a complete
UTF-8 character is visible. TTFT and gaps count only nonempty text. Local
TTFT starts at submission and open-load TTFT at scheduled arrival. TPOT uses
the first and last delivered IDs, divided by the number of subsequent IDs.
An empty response has no TTFT or gap and a single visible delivery has a
zero gap. Empty and single-ID responses have no TPOT. Decode rate is
undefined for zero elapsed decode time.

`Trial` accepts a precomputed schedule and uses its zero-based indices as
request IDs. It aggregates fixed-length open loads only. Keep teacher-forced
replay and natural generation in separate runs. All offers remain in the
denominator. Joint success requires the three limits, a length terminal,
the prescribed count and the terminal deadline including 250 ms for
finalization. Drain runs from the last scheduled arrival to the final
terminal event. Optional diagnostics overwrite the oldest record when
their ring fills. Only those records may be dropped without invalidating
the timing data.

The synthetic tests use the 750 ms TTFT, 50 ms TPOT and 90 ms pause limits
for 64 IDs. The disjoint sets miss one limit each by one millisecond.
These are accounting checks. A hardware benchmark and service-level
confirmation require separate measurements.
