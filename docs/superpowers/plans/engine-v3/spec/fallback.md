# When fallback is safe

Backend choice belongs to session opening. For a one-shot request, include its declared context and memory needs before selection. A reusable session stays on its chosen device until close.

|Injected condition|Automatic mode|Explicit choice or required invariant|
|---|---|---|
|Missing or incompatible module, driver or code image|Log the reason. Try an eligible alternative, then CPU if feasible.|Forced CUDA fails with the specific reason. Forced CPU never consults the device provider.|
|Several candidates|Prefer eligible accelerators by available headroom, then stable identity. Test with reversed enumeration.|A named device must run on that device. Record its stable ID and observed free memory.|
|Insufficient memory or failed startup test|Exclude the plan. Drain and release partially created state before any retry.|No fallback on a forced device. If safe cleanup cannot be established, fail the session.|
|Invalid model, malformed input or bad digest|Reject the common input error once.|Switching backends must never conceal a common validation failure.|
|Failure after backend binding|Suggest a smaller profile for capacity errors. On device loss retire the session.|No automatic restart or mid-stream migration. A new session requires an explicit new open.|
|Cancel before commit|Invalidate the epoch. Drop tentative rows and text. Retire operations before reuse.|A delayed or duplicate completion cannot advance length. Exactly one terminal result.|
|Cancel after commit|Keep delivered bytes. Suppress unclaimed fragments. Do not retract output already handed off.|The first terminal decision wins. Disconnect after a final decision is a separate delivery error.|

## Recovery test
Pause one operation before completion, cancel the request and attempt immediate reuse. It must stay busy until storage is safe. Then inject an old completion with its retired epoch. A new request must match a fresh session. Repeat with failure during open, prefill, decode and final output.

> **What counts as a CUDA pass**  
> A forced device run must record the executing device and nonzero kernel work. A fake probe proves the policy. A hardware run proves that the selected path executed.
