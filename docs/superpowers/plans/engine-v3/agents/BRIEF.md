# Delegation and return formats

Use this only when dispatching. Copy a short filled brief into the worker message. Send file paths relative to the plan directory and one absolute or repository-relative plan root. An assigned worker can start directly at the task file.

|Dispatch field|What the parent supplies|
|---|---|
|Mode|Planning, implementation, verification or read-only review as authorized by the current user request|
|Scope|Task ID, route, provider, model, feature set and target environment|
|Role|Role name, selected model, effort and the single decision or work product|
|Inputs|Task path, relevant prerequisite result IDs with one-line conclusions, route additions and native repeats|
|Ownership|Allowed files or no writes, resource lease if needed, exclusions and adjoining owner|
|Finish|One acceptance criterion, one negative control, handoff target and stop conditions|

**Worker return.** Aim for 120 words. State task and scope, status, result, changed paths, evidence or exact expected values, unresolved risk and one next action. Say which checks were only proposed. Do not attach entire logs. An unexpected blocker needs the exact missing input and the narrowest useful alternative. If the parent has supplied the task and all required inputs, start directly with those files. Do not spend a turn rediscovering the project.

**Example of a planning brief**

> You are Sol validation, high effort. Planning only, no writes or delegation. Plan root is docs/superpowers/plans/engine-v3. Review task 187 on the screen route under the synthetic W4 group 64 budget. Read tasks/187.json and its listed inputs. Assume checked integer units from 003 for this design exercise. Independently derive the one-slot and six-slot feasible ranges. Show the first binding constraint for the rejected case and distinguish model payload from physical readiness. Return a short calculation and one risk to the parent. Leave task status planned.

**Example of a review brief**

> Independent Astra review, high effort, read-only. Same planning scope. Inspect 187, the proposed arithmetic and only the referenced capacity inputs. Derive the feasible interval directly from both byte limits. Check the upper cut at a second slot. Return clear, revise or blocked, your strongest counterexample, and the remaining uncertainty. An analytical result cannot qualify a GPU.
