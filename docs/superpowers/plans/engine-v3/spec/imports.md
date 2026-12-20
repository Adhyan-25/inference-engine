# Who depends on whom

The second column defines the Phase I dependency direction. Later paths extend the graph as described in extensions.md. Keep third-party dependencies private to the adapters in assets.md. A shared entry layer registers concrete implementations for CLI and library users.

|Module|Allowed internal inputs|Responsibility and output|
|---|---|---|
|Public API|Standard C++ only|Own request options, status codes, output events and an opaque session handle.|
|Core|Standard C++ only|Checked byte counts, tensor shapes, typed views, strides, precision rules and errors.|
|Platform|Core|Files, clock, memory observations, CPU capabilities and optional module loading. No vendor SDK in this layer.|
|Store|Core, platform|Read a local artifact and expose validated weight metadata plus lifetime-bound storage.|
|Text|Core|Render the pinned prompt format, encode IDs and decode complete UTF-8 output. Isolate tokenizer dependencies.|
|Backend contract|Core|Describe supported shapes, scratch size, device allocations, kernels and completion tokens.|
|CPU or CUDA|Core, backend contract|Implement primitives, own private buffers and signal completion. Backends never import each other.|
|Device bridge|Core, platform, backend contract|Load the package-local module and adapt its versioned C boundary to the internal contract.|
|Qwen decoder|Core, store metadata, backend contract|Specify operation order, position rules and selected output rows. Accept backend-owned weight handles.|
|Runtime|API, core, platform, store, text, decoder, backend contract|Choose from registered backends, check capacity, own sessions and commit token state.|
|Entry and CLI|Entry uses runtime, CPU registration and device bridge. CLI uses API.|Register factories in the entry layer. CLI and benchmarks consume the same installed API.|

## Enforce the boundaries
A build check rejects kernels that import the runtime, vendor headers in public interfaces and release targets that depend on the reference generator. Use matching C++ toolchains for public consumers. Only the private module bridge defines a versioned binary contract.
