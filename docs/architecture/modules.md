# Module boundaries

## Public C++ source contract

Build consumers of [session.hpp](../../include/inference/session.hpp) with the
same C++20 toolchain, standard library and runtime settings as the engine.
The header declares the session API. The tiny diagnostic does not implement
or install a session library.

The entry layer registers providers. The runtime selects one when opening
a session and returns a move-only handle on success. Failure returns an empty
handle. The caller keeps that handle alive until all calls return. Closing
uses the engine's deleter.

One generation runs per session. A concurrent request returns `busy`.
The caller keeps the request and output callback alive through the synchronous
call. An event owns its text. The callback receives a reference valid only
during delivery and can keep a copy. Text carries `ok`. A terminal event has
empty text. Returning false or throwing closes the sink and makes the call
return `output_failure`. The runtime catches exceptions before returning
through the public API.

## Private provider boundary

Only [module.h](../../src/backends/contract/module.h) defines a binary interface.
The device bridge owns the loaded module and resolves the C symbol
`ie_module_query`. Keep the module loaded through the final release. Use the
platform C calling convention (`__cdecl` on Windows), natural alignment and
64-bit pointers. The caller supplies aligned storage and capacity in bytes.
Version 1 requires exactly the 24-byte table with both operations. A larger
destination is allowed. Change the version to change the table.

Both ends validate the table before opening a device. The provider owns all
allocations. It publishes only handles safe to release and cleans up anything
it keeps private. The bridge starts with a null output, adopts any non-null
handle **before** inspecting status and releases it once with that provider's
function, including on failed open. Success without a handle is a failure.
Release must drain pending readers, free partial state and never throw.

C++ providers use [guard](../../src/backends/contract/module.hpp) inside each
fallible entry point to map allocation and other exceptions to status codes.
Rust providers must use an unwind-enabled build and catch panics inside each
export with `std::panic::catch_unwind`, including destruction of temporary
values. Keep cleanup infallible. No exception, panic, allocator or language
object crosses the C boundary. The fake provider exercises C++ containment.
Rust integration and dynamic module loading require separate tests.
