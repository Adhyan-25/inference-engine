# Prepare the external Qwen tokenizer and checkpoint

On a machine with network access, open the [pinned Qwen2.5-0.5B-Instruct
snapshot](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
Review the model's license on the repository page. Download the five files
listed in `model-manifest.json` in this package. Use the full binary model
file and preserve the JSON bytes, including line endings.

Store the files together under a separate local directory. An example is
`C:\Models\Qwen`. Copy that directory to the offline machine. Run the
following from the extracted package directory in Command Prompt.

```bat
bin\inference.exe --model "C:\Models\Qwen" --inspect
bin\inference.exe --model "C:\Models\Qwen" --chat --max-output 8 < prompt.txt
```

The inspection checks file lengths and SHA-256 digests without creating
the weight buffers. Raw and chat generation use the same local files.
The executable does not fetch missing assets. Use UTF-8 for prompt files.
