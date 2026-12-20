# What can break between machines

Treat these as executable requirements for future tests. A successful compile leaves questions about runtime libraries, paths, byte representation and output delivery.

|Boundary|Required design decision|Test that exposes a bad port|
|---|---|---|
|Data widths [11]|Use fixed-width disk and bridge fields. Windows uses 32-bit long even on x64. Narrow to host sizes only after bounds checks.|Use synthetic offsets beyond 4 GiB, overflow near the field limit and unaligned input. Avoid allocating a multi-GiB fixture.|
|Compiler and ABI [12, 20]|Build matching runtime variants. Keep ownership with the allocating module. Record compiler, C runtime, C++ library and ABI floors.|Mix a wrong module version and architecture. Inspect transitive libraries on a clean host and exercise repeated allocation and release.|
|Windows I/O [13, 14]|Use UTF-16 paths and native console I/O. Use UTF-8 bytes for redirection. Preserve input bytes including line endings.|Read a non-ASCII model path with spaces. Compare a real console, redirected file and pipe. Detect ARM64 versus emulated process.|
|Linux [15, 16]|Observe applicable cgroup and ancestor limits when available. Handle SIGPIPE and EPIPE in the CLI. Keep process-wide signal policy outside the library.|Constrain a container below host RAM, hide counters and close a pipe mid-character. Exercise both read-only and case-sensitive paths.|
|macOS [17]|Set a deployment target for every component. Check each architecture slice and resolve libraries relative to the installed bundle.|Relocate the bundle. Test composed and decomposed filenames and a case-sensitive volume. Keep translated results separate.|
|Toolchains [04, 18]|Separate host tools from target libraries. Audit tokenizer build scripts and native compilation flags. Keep machine-specific paths out of presets.|Cross-build with host-only tools and a clean sysroot. Inspect binaries and run on a baseline native CPU before claiming support.|

> **Packaging policy**  
> Test each supported combination in its intended distribution channel. Record signing, loader and redistribution requirements before publishing. An unsigned local development run is evidence for that environment only.
