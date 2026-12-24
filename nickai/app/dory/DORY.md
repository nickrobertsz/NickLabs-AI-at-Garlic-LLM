# Dory 2.0 4B on the PS4: checks and measurements

How it works: `docs/DORY.md` in the NickLabs AI folder.

`engine/pc/convert_dory.py` (model.idx + weights), `engine/pc/dory_tokenizer.py`, `docs/c10/build_dory.py` (kernels.bin), `native-app/tools/make_bundle_dory.py` (bundle.json and trust record).
Request field `loops` (1 to 4), or `default_loops` in the configuration. Changing it between requests starts the conversation cache again; no reload.

Checked on the PC before the first run on a console:

| Check | Result |
| --- | --- |
| `test_dory.py`: GPU kernels in float against the PyTorch reference, K 1, 2, 4 | largest log-probability difference 2.1e-5 |
| `test_engine_dory.py`: engine_dory.inc + converted model against the reference with the same 4-bit weights | KL 0.0000 (K1), 0.0042 (K2), 0.0049 (K4; one attention cache for all loops) |
| `test_tokenizer.py` against Hugging Face | 40,835 texts, 0 different |
| `test_app_dory.py`: the app's API with the real engine code | 8 of 8 |

Memory in the console's 4448 MiB: 3412 MiB with a 65,536 token context and states for four loops.
4-bit weights against float (`quant_dory.py`, 109 positions): mean KL 0.081 (K1), 0.063 (K2); with the GDP layers in float 0.043 and 0.036.
GPTQ weights (`gptq` variant, the one used on the console), different held-out text: mean KL 0.046 at K2, against 0.084 for the plain 4-bit weights on the same text.

## On the console (standard PS4)

| Loops | Writing, tokens/s | Reading 659 tokens, s |
| --- | --- | --- |
| 1 | 45.6 | 7.0 |
| 2 (default) | 32.7 | 10.7 |
| 3 | 25.4 | 13.4 |
| 4 | 20.7 | 16.6 |

## Long context

The attention cache can be stored in 16 bits (k16, up to 120,704 tokens), 8 bits (k8, up to 176,512) or 4 bits (tq, up to 262,144).
Test: ten six-digit codes hidden in documentation text at depths from 5 to 95 percent, one question for each, 2 loops.

| Cache | Tokens | Codes found | First reading | Each later question | Writing, tokens/s |
| --- | --- | --- | --- | --- | --- |
| 16-bit | 3,746 | 10 of 10 | 57 s | not listed | 31.2 |
| 16-bit | 119,767 | 10 of 10 | 84.6 min | 3.7 s | 11.4 |
| 8-bit | 119,767 | 10 of 10 | 87.2 min | 3.8 s | 11.1 |
| 8-bit | 175,768 | 10 of 10 | 168.8 min | 4.8 s | 8.5 |
| 4-bit | 3,746 | 10 of 10 | 58 s | 1.5 s | 30.8 |
| 4-bit | 119,767 | 10 of 10 | 93.6 min | 4.0 s | 10.4 |
| 4-bit | 260,768 | 10 of 10 | 373.0 min | 7.0 s | 5.7 |

The 4-bit cache agrees with the reference on the PC (KL 0.0039 at K1, 0.0063 at K2).
Each row is one run. Finding a code shows that the text is reachable at that length; it does not measure reasoning over the whole text.
