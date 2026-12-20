# Windows x64 inference CLI

Point `--model` to the local directory containing the pinned
`model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`
and `tokenizer_config.json`. Inspection verifies the snapshot without
materializing weights or reading stdin.

```text
inference.exe --model DIRECTORY [--inspect] [--chat | --raw] [--max-output N]
              [--memory-bytes N] [--backend cpu | auto | cuda] [--ids] [--scores FILE]
```

Run these examples in Command Prompt with a UTF-8 prompt file.

```bat
inference.exe --model "C:\models\qwen2.5-0.5b" --inspect
inference.exe --model "C:\models\qwen2.5-0.5b" --ids < prompt.txt > answer.txt
inference.exe --model "C:\models\qwen2.5-0.5b" --chat --max-output 16 --scores last.f32 < prompt.txt
```

Generation reads the full prompt through EOF. In an interactive Windows console,
finish with Ctrl+Z and Enter. Console input and output use UTF-16. Redirected
streams use UTF-8 bytes without newline conversion. Whitespace and line endings
in the prompt count as input. Use UTF-8 without a BOM for exact prompt matching.

The defaults are raw input, CPU, one generated ID and a 1,536 MiB memory limit.
Use `--chat` for one user message with the fixed chat template. Set a positive
byte limit with `--memory-bytes`. The input limit is 65,536 UTF-8 bytes.
The formatted prompt and requested output must fit together in 4,096 positions.
The CPU package supports automatic selection. Forcing CUDA requires an available
CUDA profile.

Standard output contains only generated text with no added newline. Standard
error records the model path, requested backend, limits, input mode and final
`status=...` line. For generation, `--ids` adds one line such as `ids=12,34`
with committed non-stop IDs, including IDs with no visible text. A first-ID stop
produces `ids=`. Inspection reports layer count, vocabulary size, weight bytes
and planned load bytes on standard error.

On successful generation, `--scores FILE` writes the last projected row before
masking, in vocabulary order. The pinned model produces 151,936 little-endian
IEEE binary32 values, 607,744 bytes with no header. Choose a new filename.
An existing file causes an I/O failure and remains intact. Score export
happens after text delivery, so an export error can follow visible text.
A disconnected output stream stops delivery. The CLI does not replay text.

## Exit codes

| Code | Final status | Meaning |
| --- | --- | --- |
| 0 | `ok`, `stopped`, `length_limit` | Inspection succeeded, a stop ID was selected or the output limit was reached |
| 2 | `invalid_input` | Invalid arguments, malformed UTF-8 or rejected input or length |
| 3 | `unsupported_profile` | Requested profile unavailable |
| 4 | `corrupt_artifact` | Model verification failed |
| 5 | `out_of_memory` | Insufficient memory or allocation failure |
| 6 | `backend_failure` | Execution failed |
| 7 | `busy` | The session already has an active request |
| 8 | `output_failure` | Standard stream or score file I/O failed |
| 9 | `cancelled` | The session reported cancellation |

If standard error itself fails, the exit code is 8 and the final line may be absent.
