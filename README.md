# Flash-Next on two or three cards: per-device expert tables for a layer split

> **AI-assisted work.** The code on these branches was written with an AI coding assistant (Claude Code), which also ran the builds and tests on my machine. I directed the work and reviewed the results. Every commit carries a `Co-Authored-By` line that says so.

This page replaces the project README on this branch only. The original llamAmpere README is unchanged in [README-llamAmpere.md](README-llamAmpere.md).

Upstream pull request: [JakeATX/llamAmpere#150](https://github.com/JakeATX/llamAmpere/pull/150), opened from `multi-gpu-device-tables-pr`. Upstream issue: [JakeATX/llamAmpere#123](https://github.com/JakeATX/llamAmpere/issues/123).

## Branches

| Branch | Base | What it is |
|---|---|---|
| `multi-gpu-device-tables-pr` | upstream `main` at `27025089a` (#147) | Current work, 12 commits. The branch of pull request #150. |
| `multi-gpu-device-tables` | v0.6.4 (`a5d8684`) | The first version. Kept for reference. |

Older branches on this fork (`multi-gpu-device-tables-main`, `repro/side-stream-input-keep`) are from the v0.7.2 base and are superseded by the branch above.

## Purpose

Flash-Next's device expert tables work on one card only. This branch makes them work per card when the model is split by layer (`-sm layer`, the default). Each card holds the experts of the layers it runs. One-card behaviour is unchanged.

What that buys depends on whether the whole model fits on the cards:

- **It does not fit** (AI3 on two 24 GB cards): stock `main` runs on host experts and writes under 1 token/s. This branch writes about 88.
- **It fits** (AI3 or AI4 on three 24 GB cards): stock `main` places everything on the cards itself. This branch writes 13 to 18% faster and loads in about half the time. It reads the prompt 15% faster for AI3. For AI4 the reported prompt speed is 8% lower, but the read itself is not slower: the branch rebuilds its expert cache after the read and the server counts that time as prompt time (see "Known issues and limits").

## How it works

Flash-Next is a mixture-of-experts model: 512 experts per layer, of which a few are used per token. The experts are too large to treat like ordinary weights (43 GiB for AI3, 54 GiB for AI4), so the engine keeps them in host memory and holds a cached subset on the GPU, with a small "device table" per expert tensor that tells the GPU kernels where each cached expert is. Upstream builds those tables for one GPU.

With a layer split each card runs a block of layers (17 / 16 / 15 on three cards here). This branch:

1. sends each expert to the card that runs its layer, instead of to the first card;
2. builds one set of device tables per card, sized to that card's free memory;
3. lets the prompt-reading graphs take experts that are already on the card by a copy on the device instead of an upload from host memory, and runs the large expert operations on the layer's own card;
4. when a card is short of memory, reads the prompt in smaller chunks instead of failing the request or borrowing from the expert cache;
5. keeps the drafter working on a split.

On three 24 GB cards all AI3 experts end up resident on the cards, so no expert has to be fetched from host memory while writing. On two cards about 11 GiB of AI3's experts stay in host memory and are served through the cache.

## Results on `main` at `27025089a`

One prompt of about 86,000 tokens, 1,024 tokens written, 3 runs per row unless noted. Writing / prompt reading in tokens/s. "Stock" = upstream `main`, "branch" = `multi-gpu-device-tables-pr`, both built the same way.

| Setup | Stock | Branch | Load, stock / branch |
|---|---|---|---|
| AI3, 3 cards | 76.7 / 1,796 | 90.6 / 2,089 | 26.4 s / 13.7 s |
| AI3, 3 cards, answer reserve off | 90.4 / 1,799 | 102.1 / 2,064 | |
| AI3, 3 cards, no drafter | not run | 70.5 / 2,241 | |
| AI3, 2 cards, cache reserve 3072 | 0.62 / 223 (1 run) | 87.8 / 1,320 | 20.3 s / 13.7 s |
| AI3, 2 cards, default cache reserve | | 93.8 / 413 | |
| AI4, 3 cards, cache reserve 3072 | 63.0 / 1,644 | 74.2 / 1,513 | 30.0 s / 14.7 s |
| AI4, 3 cards, default cache reserve | | 79.5 / 1,007 (one run at 351) | |
| AI3, one card, cache auto-size off | 49.8 / 2,452 | 48.8 / 2,465 | 13.2 s / 13.2 s |

- A second set of 3 runs on the AI3 3-card row: stock 78.4 / 1,804, branch 92.9 / 2,080.
- With the drafter on, single runs move by several tokens/s (draft acceptance 44 to 64%).
- Draft acceptance per run on the AI3 3-card row: branch 44 / 54 / 59%, stock 50 / 49 / 51%. With the answer reserve off: branch 64 / 61 / 59%, stock 60 / 63 / 62%.
- The two-card stock run took 34 minutes for one request. Its log says "MoE placement: experts do not fit on the GPU at ctx 131072 (-3236 MiB left): expert arena placement kept", then "it runs on host experts".
- For AI3 and AI4 on three cards the stock log says "all experts, weights and KV at ctx 131072 fit on the GPU ... stock GPU placement, expert arena and MoE cache off". AI4 fits with 841 MiB to spare.

**30-minute mixed run, AI3 on 3 cards, default settings:** 103 requests, 0 failed, 0 empty answers.

| Request type | Count | Writing tok/s, first half / second half | Min / median / max |
|---|---|---|---|
| Short prompt | 50 | 135.3 / 132.1 | 84.1 / 132.7 / 186.0 |
| 20K-token prompt | 35 | 96.2 / 94.4 | 85.9 / 95.0 / 110.7 |
| 86K-token prompt | 18 | 89.4 / 88.9 | 78.7 / 89.2 / 105.1 |

**Turn test, AI3 on 3 cards** (a 15,400-token conversation continued over 8 turns; every second reply is sent back edited):

| Settings | First read of 15.4K tokens | Plain turn, time before writing | After an edited reply |
|---|---|---|---|
| Default | 25.8 s | 2.5 s | 7,783 tokens re-read, 6.4 s |
| `LLAMA_MOE_CACHE_RELEASE_PROMPT=0`, `LLAMA_SJKVARN_EXACT_CKPT=1`, `LLAMA_SJKVARN_EXACT_MAX_TOKENS=200000` | 24.9 s | 0.14 s | 150 tokens re-read, 0.45 s |

The re-read after an edited reply is upstream behaviour (one card does the same); the 2.5 s on a plain turn belongs to the split, see "Known issues".

## Test setup

- Windows 11 Pro, Threadripper 9970X (32 cores), 128 GB RAM. 3x RTX 3090 (24 GB each); card 0 also drives the display.
- GPU clocks locked for every benchmark: `nvidia-smi -lgc 1800,1965`. Power limit 330 W per card. NVIDIA "CUDA - Sysmem Fallback Policy": Prefer No Sysmem Fallback.
- Model files on an NVMe drive. AI3: `jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI3`; AI4: the AI4 file of the same family; drafter `mtp-Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2S-B.gguf`; expert profile `data/moe/flash-next-experts.strp`.
- Build: MSVC 14.50, CUDA 13.3, Ninja, Release, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_CCACHE=OFF`.

### Launch commands

Environment for every run: the variables from `data/moe/flash-next.env`, and `CUDA_DEVICE_ORDER=PCI_BUS_ID`.

Branch, 3 cards (base command):

```
llama-server -m <AI3 first shard> -md <MTP drafter> --moe-profile data/moe/flash-next-experts.strp -ctk sjkvarn4 -ctv sjkvarn4 --moe-skip -ngl 999 -fa on -b 131072 -ub 8192 --fit off --moe-arena on --moe-cache on --ctx-checkpoints 4 -c 131072 -t 8 -tb 8 --parallel 1 --spec-type draft-mtp-adaptive --spec-draft-n-min-adaptive 3 --spec-draft-n-max 4 --moe-skip off
```

| Name in the table | Change to the base command |
|---|---|
| stock | stock build; leave out `--fit off --moe-arena on --moe-cache on` |
| answer reserve off | add `--reasoning-answer-reserve 0` |
| 2 cards | add `--device CUDA1,CUDA2` |
| cache reserve 3072 | environment `GGML_CUDA_MOE_CACHE_RESERVE_MB=3072` |
| AI4 | `-m <AI4 first shard>` |
| no drafter | leave out `-md`, use `--spec-type none` |
| one card | add `--device CUDA1`, use `-c 110592`, leave out the final `--moe-skip off`, keep `--fit off --moe-arena on --moe-cache on` on both builds |
| cache auto-size off | environment `LLAMA_MOE_CACHE_AUTO=0` |

Repeatable settings (identical-output tests): the base command with `--spec-type draft-mtp --spec-draft-n-max 3 --moe-skip off --moe-skip-budget 0 --moe-skip-rank-floor 0 --no-spec-mb-mtp --no-moe-cpu-split` in place of its last four options, and `LLAMA_MOE_BANK_DET=1`, `GGML_MOE_CACHE_DET=1` in the environment. Requests at temperature 0 with logprobs, 256 tokens.

### Settings that change the numbers

- **Expert cache reserve (`GGML_CUDA_MOE_CACHE_RESERVE_MB`).** On a setup where the experts do not all fit on the cards (two cards, AI4), set it to 3072. With the default the prompt scratch does not fit and long prompts are read in small chunks (two cards 413 tokens/s instead of 1,320). Environment variable only. The branch does not change the default.
- **Answer reserve (`--reasoning-answer-reserve`, on by default).** The server closes the thinking block when half the token budget is used; draft acceptance and writing speed are lower with it, on stock builds too. Numbers measured on v0.6.4 compare with the "answer reserve off" rows.
- **One-card cache auto-size (new in `main`, not from this branch).** With `-ub 8192` and the drafter on, one-card Flash-Next writes 15.5 tokens/s and reads the 86K prompt at 245 tokens/s on stock `main`: the auto-size reserves 1.9 MiB per ubatch row above 512 (14,592 MiB), which leaves the expert cache about 0.5 GB. `LLAMA_MOE_CACHE_AUTO=0` gives 49.8 / 2,452. The one-card rows and one-card references here were made with it off.

## Correctness

Checked with the repeatable settings, comparing token IDs and logprobs, on 5 prompts (three short, one of 20,600 tokens, one of 86,000 tokens):

- One card: branch = stock `main` on all 5 prompts.
- 3 cards = stock `main` on one card on all 5 prompts (logprob difference 0.00000) when both sides read the prompt in the same chunk size: `-ub 256` on both, and `LLAMA_B1=0 LLAMA_B1_LAYER_RESERVE=0` on the one card. At default settings the short prompts are identical and the long ones differ, because one card uses B1 prefill and smaller chunks.
- 3 cards repeat exactly over 2 passes on each of 2 server starts.
- 2 cards: 2 passes identical on all 5 prompts; equal to one card on the short prompts.
- Drafter off, adaptive draft depth, `-ts 15,16,17`, `-ts 18,16,14`: identical on the short prompts.
- AI4 on 3 cards = stock `main` with AI4 on one card, on the short prompts.

## The side-stream fault

While building the first version I found a memory lifetime fault in the CUDA side-stream code: with a layer split, a card's copy of a graph input (the positions) could be reused before the side stream had finished reading it, and the output then changed from run to run with the drafter on. Upstream `main` contains the fix since #147 (`ggml_cuda_side_input_needs_keep` in `ggml-cuda.cu`, off switch `GGML_CUDA_SIDE_INPUT_KEEP=0`), so this branch no longer carries one. On this base the branch repeated 5 of 5 passes even with the switch off, so I can no longer show the fault here; on the v0.7.2 base it showed in 4 of 4 later passes.

## Known issues and limits

- **Fixed cost per request on a split.** With 2 or 3 cards a small request waits about 2.5 s before the first token: after each prompt the expert cache is re-planned and the per-card tables rebuilt. Workaround: `LLAMA_MOE_CACHE_RELEASE_PROMPT=0` (about 0.15 s). With it, short prompts are no longer token-identical to one card.
- **Cache reserve on tight setups.** Set `GGML_CUDA_MOE_CACHE_RESERVE_MB=3072` for two cards and for AI4 (see above).
- **AI4 prompt speed on 3 cards** is reported 8% below stock `main` (1,513 against 1,644 tokens/s). The read itself is about 4% faster than stock (47.5 to 48 s against 49.7 to 50.5 s for the 86K prompt). The server's prompt time runs up to the first written token, so it also counts the fixed cost above, which is larger for AI4: about 6 s (cache restore 2 s, re-plan 0.5 s, cache warm 3 to 3.5 s, device tables 0.4 s). Stock has all experts on the cards and no cache to rebuild. Effect: the first token comes about 4 s later than on stock, then the branch writes faster. A whole request (86K prompt, 1,024 tokens written) takes the same time on both: 66.7 and 70.1 s against 67.8 and 69.5 s. The first request after a start is slower (76.9 s against 69.3 s; the cache restore takes 6 s there). For AI3 the same work is about 2.2 s and the read is 19% faster, so it does not show. `LLAMA_MOE_CACHE_RELEASE_PROMPT=0` does not help for AI4 with a long prompt: the reported prompt speed equals stock (1,639 to 1,659), but the rebuild then runs after the first token, writing falls to 45 to 50 tokens/s and the whole request takes 73 to 75 s.
- **Off on a split:** `--moe-skip`, expert swap, miss staging and the CPU split. Run with `--moe-skip off`.
- **Long prompts on tight setups:** the prompt chunk size follows free card memory, so long prompts are comparable only at a pinned `-ub`.
- **Log line on a split:** "MoE cache auto-size needs exactly one GPU (found 3); pass --moe-cache-mib N" at every start. From `main`, harmless here.
- **Not run:** Linux, the project's CI, `llama-bench`. Only this one machine and CUDA architecture 86.

## Tests

- 100 of 129 test programs build on Windows. Their pass / fail list is the same with this branch and with stock `main` (75 pass).
- `test-moe-cache` builds on Windows with this branch: 16 of its 37 single-case options pass, 16 fail, 5 time out, the same list on stock `main` with only that commit added.
- `test-backend-ops` on CUDA: about 42,000 cases pass and about 100 fail on stock `main` and on the branch alike (MUL_MAT_FUSION, MOE_BANK_MIXED, MOE_BANK_MIXED_EXACT, MUL_MAT_SHARED_SRC1, INKGFFNP9); which cases fail changes from run to run. It needed a local `setenv` shim to compile with MSVC.
- There is no new test for the layer split.

## What the commits do

- `cef93c186`, `9985ef1f9`: experts go to the card that runs their layer; device tables per card.
- `b06fc8e9a`, `fe09fcaa5`, `157d3cf2c`, `f804a7fa5`: long-prompt speed on a split (experts copied on the device, full prompt chunks, large expert ops on the layer's own card, one kernel per resident tensor).
- `3257ff945`, `1f270574e`, `0d97f3eb9`: tight card memory (smaller prompt chunks instead of a failed request or a loan from the expert cache, tensors that are only partly on a card).
- `ca3b0dfde`: fixes "overlapping host registration rejected" errors when some experts stay in host memory.
- `3864678be`: a draft context never gets pipeline parallelism, so the drafter works on a split.
- `4296a5939`: `test-moe-cache` builds on Windows.

## Earlier results on v0.6.4 (`multi-gpu-device-tables`)

Same machine and benchmark, measured 2026-11-15 to 2026-11-18. v0.6.4 has no answer reserve.

| Setup | Writing tok/s | Prompt tok/s |
|---|---|---|
| v0.6.4 as shipped, 3 cards visible (1 run) | 0.7 | 213 |
| v0.6.4, one card, upstream flags | 72.0 | 2,299 |
| Branch, one card, upstream flags | 71.8 | 2,289 |
| Branch, 3 cards, `--moe-skip off` | 103.5 | 2,143 |
| Branch, 2 cards, `--moe-skip off` | 97.9 | 1,345 |
| Branch, 3 cards, AI4 file, `--moe-skip off` | 91.5 | 1,605 |

---

Drafted with Claude Code. Measurements were made on my machine between 2026-11-15 and 2026-11-30.
