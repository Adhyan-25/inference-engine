# Check every speculative exit

Use the same prefix on the target-only and speculative paths. Begin with 17 valid KV rows and an already delivered pending ID A. The draft proposes B, C and D. No stop ID is visible text.

|Outcome|New visible IDs|Committed KV and next action|
|---|---|---|
|B rejected for X|X|18 rows through A. X is pending. Discard every proposed row.|
|B accepted, C rejected for X|B, X|19 rows through B. X is pending. Drop C and D.|
|All accepted with room for Y|B, C, D, Y|21 rows through D. Y is the target bonus and remains pending.|
|Only two outputs left|B, C if both match|Truncate the proposed depth before launch. End at the cap with no bonus or extra forward pass. Retire the private range.|
|C is an accepted stop|B|End once. Suppress the stop and later IDs. No draft continuation or bonus is released.|
|Cancelled before commit|None|The old 17 rows remain the last committed prefix. Retire every tentative write after completion.|

## A probability check with no model involved
For IDs A, B, C and D use target probabilities 0.5, 0.2, 0.2, 0.1 and draft probabilities 0.2, 0.5, 0.2, 0.1. The accepted mass per ID is the smaller of the two probabilities. That gives 0.2, 0.2, 0.2, 0.1. Only a proposed B can be rejected, with conditional probability 0.6.

The total rejected mass is 0.5 times 0.6, or 0.3. The only positive target deficit is on A. Every replacement must therefore be A. Final mass is exactly the target. Repeat with the 100,000-draw check from task 122 and preserve the seed [30].

> **Define what must match**  
> Greedy verification must reproduce target IDs. Correct stochastic verification must reproduce the distribution. Different valid random draws may yield different text. Freeze the random stream contract for deterministic replay of a single configuration.
