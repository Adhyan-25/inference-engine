# Inference engine · agent entry

**v3 · 2026-12-20 · design only.** No implementation or hardware result is claimed. The current request covers planning and review only. A task file describes future work and grants no permission to implement it.

Build the numerical core in C++20 with custom CPU and CUDA kernels. The scalar CPU path is the portability baseline. Optimize on the 4 GB GTX 1650 as one constrained profile. Treat ROCm/HIP, Triton and multi-GPU as independent lab qualifications. Run existing inference engines only as external benchmark processes.

For delegated work, see the [agent guide](AGENT-GUIDE.md). Each task includes its preferred owner, effort and independent review path.

## Read just enough

1. For the next planning session open [the current handoff](handoff.json). For another objective pick one line of [routes.tsv](routes.tsv), then open the matching file in `routes/`.
2. Use that route's ordered IDs. Read the first unresolved [task](tasks/001.json) and the files in its `read` list. Paths in JSON are relative to this directory. `locations` are proposed paths relative to the repository root.
3. Check direct prerequisites and any route-specific edges against matching evidence. Reuse valid summaries. Open a predecessor only if evidence is missing or ambiguous. Never infer readiness from numbering.
4. Read [evidence rules](EVIDENCE.md) when evaluating a result. Keep assumptions, negative findings and measurements separate. A blocked accelerator route leaves independent CPU work available.

## Choose the scope

- [First scalar token](routes/tiny.json) uses 15 tasks and synthetic inputs. [Capacity screen](routes/screen.json) needs four tasks.
- [Architecture and milestones](ROADMAP.md) covers all phases. [Critical review](REVIEW.md) lists failure modes and resolution tests.
- [Task index](index.tsv) and [milestones](milestones.json) support targeted lookups. Numeric source references resolve by ID in [sources.jsonl](sources.jsonl).

This directory is self-contained. Older plans are historical context. Start with a route instead of loading every file.
