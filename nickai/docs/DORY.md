# How Dory 2.0 runs on a PS4

[Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) is a language model by NVIDIA. It runs on one PlayStation 4, on the GPU, offline.
The model is NVIDIA's (OpenMDW 1.1 licence). The engine is [Garlic LLM](https://github.com/leonardo-alegria/garlic-llm) by Leonardo Alegría. The Dory support described here is our addition to that engine. No model weights are in this repository.

Measurements and how to repeat the checks: [DORY.md in app/dory](../app/dory/DORY.md).

## Why this model suits the console

An app on the PS4 gets about 4.3 GiB of memory for the GPU, so the size of the weights decides what fits. Dory reuses part of its layers: more thinking per word costs time, not memory.

```
 token ─► embedding ─► input block ─► middle block ─► output block ─► next token
                       14 layers      24 layers        14 layers
                                      runs 1 to 4 times,
                                      same weights each time
```

The number of passes ("loops") is chosen per request with the field `loops`. The default is 2.

## The layers

| Kind | Layers | What it does | What it remembers |
| --- | --- | --- | --- |
| Gated delta product (GDP) | 23 | a recurrent layer: 96 small matrices (64 x 32) are updated with every token | a fixed 900 KiB per layer and loop, however long the text is |
| Attention | 6 | 24 query heads share 8 key/value heads; no position encoding | a key and a value for every token |
| MLP | 23 | squared ReLU, 3072 to 12288 and back | nothing |

Only 6 of the 52 layers store something for every token. That is what makes very long texts possible on this machine.

## What happens for one token

1. The input block runs once. Its result is kept.
2. Each loop starts from the current state plus that result and runs the 24 middle layers. Small correction vectors tell the layers which loop this is and how many there will be.
3. A learned gate decides how much of the loop's result goes into the state.
4. The output block runs once, then the GPU picks the next token.

The correction vectors depend only on the loop and the number of loops. There are ten such pairs for 1 to 4 loops, so the converter calculates them once on the PC and stores them with the weights.

## How it was fitted to the PS4

* **Weights in 4 bits.** The converter turns the original files into 2.1 GiB in Garlic's 4-bit layout. The rounding uses GPTQ, which chooses the rounded values by their effect on the output.
* **GPU programs.** The PS4 GPU is an AMD GCN part (gfx701). The new operations are written in OpenCL C and compiled to its machine code with Zig's clang. The build stops if it finds instructions this GPU cannot run. Matrix products and most of the attention code are Garlic's.
* **The recurrent layer.** One GPU group handles one of the 96 matrices and keeps it in registers while it works through a batch, so the matrix is read and written once per batch, not once per token.
* **Reading in batches.** A prompt is read 32 tokens at a time.
* **One attention cache for all loops.** Each loop overwrites the entries of the one before. The memory for attention therefore does not grow with the number of loops. This is a small approximation.
* **Follow-up questions.** A recurrent state cannot be wound back. The app keeps copies of it after the system text and after the last turn, so a follow-up reads only the new text.
* **Changing the model** restarts the app, because the engine's GPU memory is only given back when the process ends. The app does this by itself.

## Memory and context length

| Attention cache | Bytes per token | Longest context |
| --- | --- | --- |
| keys 16 bits, values 8 bits | 18,624 | 120,704 tokens |
| keys and values 8 bits | 12,672 | 176,512 tokens |
| keys and values 4 bits | 6,528 | 262,144 tokens, the model's own limit |

The 4-bit cache follows the TurboQuant method: each vector is rotated so that its values are spread evenly, then stored as 16 levels and one scale.
Its three GPU programs were **written by Dory itself**. One passed as Dory wrote it, on its third try; the other two needed corrections by hand.

Reading a very long text for the first time is slow: about 1.5 hours for 120,000 tokens. Later questions about the same text take about 4 seconds.

## How it was made to work

Each step was checked against the one before, so that a mistake showed up on the PC and not on the console:

1. **Reference.** An independent PyTorch version, compared with llama.cpp: same first 20 candidates for the next token on the test prompts, for 1 to 4 loops.
2. **GPU programs on the PC.** The same OpenCL source is compiled for the CPU and compared with the reference.
3. **Engine and converted weights** against the reference with the same 4-bit weights, and the tokenizer against Hugging Face on 40,835 texts.
4. **The whole app** on the PC with the real engine code.
5. **The console.** A new build runs as a trial. It is kept only if it starts and answers; otherwise the previous build comes back by itself.
6. **Long texts.** Ten hidden codes had to be found in one long document.

## Where the code is

| Part | File |
| --- | --- |
| GPU programs | `app/engine/shaders/dory.cl`, `dory_tq.h` (4-bit cache) |
| Engine | `app/engine/chat/engine_dory.inc`, `engine_dory_index.inc` |
| Converter and tokenizer | `app/engine/pc/convert_dory.py`, `dory_tokenizer.py` |
| Bundle for the console | `app/tools/make_bundle_dory.py` |
| Reference, 4-bit rounding, build and checks | `app/dory/` |

## Limits

* Dory runs on one console; it cannot be split over several.
* English is the only language NVIDIA lists for it.
* Finding a code in a long text shows that the text can be reached, not that the model reasons well over all of it.
