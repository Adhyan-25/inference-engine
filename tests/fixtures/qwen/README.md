# Read a real-model reference

The three small JSON files identify one Qwen2.5-0.5B checkpoint.
`anchors.json` pins the oracle manifest and independent text fixture.
`manifest.json` records the model revision and SHA-256, reference code,
environment, rounding points, per-mode output index digests and storage drift.
`inputs.json` supplies the exact teacher-forced IDs. Only the raw Hello and
uneven cases are for calibration. Keep the chat case held out.

Use the [offline generator](../../../tools/reference/qwen/README.md) to
populate `build/qwen-references/` when needed. The reader uses the Python
standard library and requires neither model weights nor an installed engine.
From the repository root run the following commands.

```powershell
python -B tools/reference/qwen/anchors.py
python -B tools/reference/qwen/anchors.py --mode source
python -B tools/reference/qwen/test_anchors.py -v
```

The default mode checks all 163 stored-precision files. Pass `--root` with
the directory containing `stored/` and `source/` to use another local copy.
To read one checkpoint, import `Anchors` with `tools/reference/qwen` on
the Python module search path.

```python
from anchors import Anchors

reference = Anchors()
keys = reference.row("chat", "b12.k_store", 29)
near = reference.row("uneven", "logits", 8)
```

The constructor checks the manifests, token IDs and index dimensions.
`row` verifies just the requested array before returning one FP32 row.
Positions start at zero. The raw, chat and uneven prompts end at 0, 29
and 16. For every input position the files cover layers 0, 12 and 23.
The uneven case crosses the 16-token chunk boundary and has an extra
full logit row at position 8, where tokens 13 and 11 nearly tie.
All four logit rows include the entire 151,936-element vocabulary before
filtering. The row reader refuses requests for unrecorded logit positions.
