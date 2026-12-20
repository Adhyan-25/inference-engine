# Check the local model and prompt fixtures

Use the five original files from the [pinned Hugging Face snapshot](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
Place the files named in the [manifest](../../assets/manifests/qwen2.5-0.5b.json)
in `assets/weights/qwen2.5-0.5b/`. Keep the original bytes, including JSON line
endings. Acquisition is a separate preparation step. Both tools here work offline
and the engine does not call either tool.

From the repository root with CPython 3.13.18, check all file sizes and SHA-256
digests. The verifier also accepts another local directory as its sole argument.
The negative tests use temporary files and run without a checkpoint.

```powershell
python -B tools/assets/verify.py
python -B tools/assets/test_verify.py -v
```

## Reproduce the text oracle

Prepare the Python packages once in a separate directory. The local tokenizer
and template only use the three packages below. No Hub client is needed.

```powershell
uv pip install --no-deps --target build/text-oracle --python 3.13.18 tokenizers==0.21.4 Jinja2==3.1.6 MarkupSafe==3.0.3
$env:PYTHONPATH = 'build/text-oracle'
python -B tools/assets/text.py
```

The oracle checks the pinned tokenizer files before use, renders one user
message with the checkpoint's template and assistant prefix, and encodes
without adding special tokens. Decoding preserves template controls.
Each `normalized` field holds NFC text. The `rendered` field preserves the
original user text before normalization. A null stream fragment means that
the decoder emitted no text for that token.

The default check compares the full UTF-8 fixture byte for byte. Use
`python -B tools/assets/text.py --write` only to deliberately regenerate it.
The oracle imports no native adapter or engine code and reads no product output.
