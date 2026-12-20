# Inference CPU development package

The executable targets native Windows x64. It uses the Windows Universal CRT
and system libraries. LLVM-MinGW links the C++ runtime statically. The private
Rust adapter includes Hugging Face Tokenizers 0.21.4 with fancy-regex and the
dependencies listed in `notices/rust-licenses.tsv`. The package includes
the license files shipped with the resolved crates and toolchains. Rust's
library credits are in `notices/rust/COPYRIGHT-library.html`.

Model weights, tokenizer assets and their licenses remain external. Follow
`MODEL.md` to prepare the exact Qwen snapshot. The program reads the model
directory given on the command line and makes no Hub requests. See
`CLI.md` for command syntax, memory defaults and exit statuses. Keep the
executable and these notices together when moving the directory.

This unsigned developer build has no platform release qualification.
