# Inference engine · start here

This is a planning package. The latest user request controls the work mode. No engine implementation has been authorized by these files.

- **Parent** — open [handoff.json](handoff.json), one route, and the first eligible task. Read [AGENT-GUIDE.md](AGENT-GUIDE.md) for team decisions. Up to six subagents may work within actual slot limits. Start with one bounded assignment.
- **Worker** — open only the assigned `tasks/NNN.json` and its `read` files. The parent provides prerequisite results and exact ownership. Return the outcome, evidence, risks and next action. Do not delegate again.
- **Reviewer** — use the same task, the proposed change and evidence plus [agents/REVIEW.md](agents/REVIEW.md). Inspect the smallest relevant references. Keep review independent and read-only.

Each task's `assignment` chooses Luna, Sol or Astra via [agents/team.json](agents/team.json). Task IDs are three-digit strings. Skip historical plans, whole-directory scans and bulk transcript sharing. No need to read START, the roadmap or the full indexes for an assigned task.
