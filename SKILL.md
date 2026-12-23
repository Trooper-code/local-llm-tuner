---
name: local-llm-tuner
description: >-
  Use when downloading, tuning, benchmarking, or troubleshooting local GGUF
  models in llama.cpp, Unsloth Desktop, or LM Studio — including pulling an
  exact Hugging Face quant + sidecars, KV cache sizing (f16 vs q8_0 vs q4_0),
  n_ubatch/n_batch tuning, speculative decoding (DFlash/MTP), MoE CPU/GPU
  tensor offloading (-ot / llama-fit-params), VRAM spill diagnosis, or saving
  per-model presets to Unsloth studio.db.
---

# Local LLM Empirical Tuner (`llama.cpp` / Unsloth Desktop / LM Studio)

Follow this workflow step-by-step to download (if requested) and empirically tune local GGUF models for **this specific user's machine**. **Never copy settings blindly from another rig** (VRAM ceilings, `-ot` layer splits, `n_ubatch`, or KV cache dtypes)—measure everything on the user's actual hardware and show benchmark evidence before saving presets.

---

## Ground Rules
1. **Check before running:** Never launch `llama-bench` or `llama-fit-params` while a `llama-server` process is holding VRAM—it will OOM the GPU or corrupt measurements. Verify `llama-server` is not running (or ask the user to unload the model first).
2. **Preserve existing config:** Before editing `studio.db` (or any config file), read-modify-write only the target model key. Never wipe `chat_template_override`, `--reasoning-format`, or the user's custom system prompts.
3. **Evidence before claims:** Every recommendation (`f16` vs `q8_0`, `n_ubatch`, thread count, `-ot` split, speculative decoding) must be backed by `llama-bench` or `llama-server` log output from *this* machine.
4. **Honesty check:** If a model's active weights + KV cache exceed `VRAM + usable System RAM` (causing SSD pagefile thrashing), tell the user directly instead of pretending it will be usable.

---

## Phase 0: Acquire the Exact Quant (Optional — When Downloading a New Model)

Run this phase if the user asks you to fetch a specific model/quant (for example, one flagged by a Model Scout or release watch):

1. **Pre-flight fit & disk check:**
   - Run a quick hardware check (Phase 1) first so you know the user's VRAM, free System RAM, and free disk space on the target drive.
   - Check the Hugging Face repo file list to confirm the exact filename(s) for the requested quant (including split shards like `*-00001-of-0000N.gguf`) and any optional sidecars (`dflash-*.gguf`, `mmproj-*.gguf`).
   - If the chosen quant clearly won't fit `VRAM + ~75% of free System RAM` (or exceeds free disk space), warn the user and suggest the closest quant that *does* fit before downloading.
2. **Download only what is needed:**
   - Prefer `hf download` / `huggingface-cli download` with `--include` patterns targeting the exact quant shards and desired sidecars (do not pull an entire repo of 20 quants).
   - Place the files in the user's configured model directory (for Unsloth Desktop, check `studio.db` / `~/.unsloth` or `~/.cache/huggingface/hub`; for LM Studio, check the configured LM Studio models folder; otherwise ask or use the user's specified path).
   - Verify all expected shards finished downloading and are non-empty before moving to Phase 1/2.

---

## Phase 1: Hardware & Runtime Audit (Mandatory First Step)

Collect the user's exact machine profile before touching any model:

1. **GPU(s) & Backend:**
   - Identify every GPU (discrete + integrated), VRAM capacity, and vendor (NVIDIA CUDA, AMD ROCm/HIP, Vulkan, Apple Metal).
   - **Trap check:** If an integrated GPU (e.g., AMD Radeon iGPU / Intel UHD) is present alongside a discrete GPU, **disable the iGPU** (`gpu_ids: [0]` or `HIP_VISIBLE_DEVICES=0` / `CUDA_VISIBLE_DEVICES=0`) so layers never split onto a slow iGPU over system RAM.
   - **Safe VRAM ceiling:** Reserve **~1.5–2.0 GiB** of VRAM on Windows/Linux desktops for the OS, browser, and UI (e.g., ~14.0–14.2 GiB safe ceiling on a 16 GiB card; ~21.5–22.0 GiB on a 24 GiB card). Spilling into Shared GPU Memory destroys prefill speed.
2. **CPU & System RAM:**
   - Record **physical core count**, **logical thread count**, and **total + available RAM**.
   - Rule of thumb to verify: physical cores (`-t <physical>`) usually win for 100%-GPU models; all logical threads (`-t <logical>`) often win when MoE experts are offloaded to CPU.
3. **Runtime & `llama.cpp` Build:**
   - Locate `llama-server`, `llama-bench`, and `llama-fit-params` (check Unsloth's `studio.db` `app_settings` -> `custom_llama_cpp_path` or default bundled path).
   - Check supported flags via `llama-server --help` (specifically `--load-mode`, `--spec-type`, `draft-dflash`, `draft-mtp`, `--fit`).
   - Confirm no `llama-server` process is currently holding VRAM before benchmarking.

---

## Phase 2: Inspect the GGUF & Sidecars

For each target model, inspect its files and GGUF header metadata (do **not** guess from the filename):

1. **File sizes & sidecar files:**
   - Main GGUF total size (sum all split shards `00001-of-0000N`).
   - Check for sidecars in the same directory/snapshot:
     - `mmproj-*.gguf` (Vision projector — typically eats **0.8–1.5 GiB VRAM** even on text-only chats).
     - `dflash-*.gguf` / `dspark-*.gguf` (Speculative draft models).
2. **GGUF architecture metadata:**
   - `general.architecture` (e.g., `gemma4`, `qwen4exp`, `nemotron_h_moe`, `muse-glimmer`, `llama`).
   - `*.block_count` (layers), `*.context_length` (native max), `*.attention.head_count_kv` (KV heads), `*.attention.key_length` / `value_length`.
   - **Hybrid / tiny-KV indicators:**
     - `sliding_window_pattern` (e.g., 3:1 or 5:1 local-to-global SWA).
     - `ssm.*` / `recurrent_layers` / `full_attention_interval` (Mamba / Gated DeltaNet hybrids).
     - `shared_kv_layers` (Gemma 4).
     - `compress_ratios` / `indexer.*` (Qwen4 sparse compressed KV).
     - `ple.*` / `per_layer_token_embd` (large lookup tables that stay in host RAM / lazy-read from disk—do not count them as GPU VRAM).
     - `nextn_predict_layers` (native MTP speculative decoding).
3. **Classify the fit:**
   - **Fits 100% in VRAM:** Model GPU weights + target KV cache + compute buffer (~0.4–0.8 GiB) <= Safe VRAM ceiling -> target `-ngl 99`.
   - **MoE Hybrid (GPU + CPU RAM):** Total weights exceed VRAM, but fit inside `VRAM + ~75% of free System RAM` -> keep **100% of attention, SSM/Mamba, shared experts, and routing on GPU** (`-ngl 99`), and offload **only** routed MoE expert tensors (`ffn_(up|down|gate_up|gate)_exps`) to CPU via `-ot`.
   - **Exceeds VRAM + RAM:** Warn the user clearly that it will thrash the pagefile.

---

## Phase 3: Compute Optimal Offload Split (Oversized MoE Only)

If the model requires CPU MoE offloading:
1. Run `llama-fit-params` with the target context, KV cache type, and a safe VRAM margin (`-fitt 1536` or `-fitt 2048`):
   ```bash
   llama-fit-params -m <model.gguf> -c <target_ctx> -ctk <kv> -ctv <kv> -fa on -b 2048 -ub 1024 -fitt 2048
   ```
2. Collapse the returned per-block `-ot` list into a clean regex (e.g., `blk\.(3[5-9]|[4-8][0-9])\.ffn_(up|down|gate_up|gate)_exps=CPU`).
3. If the user already has a hand-tuned `-ot` split that packs *more* layers onto GPU than `llama-fit-params` without OOMing, preserve it and benchmark against it.

---

## Phase 4: Empirical `llama-bench` Sweep

Run `llama-bench` pinned to the discrete GPU (`CUDA_VISIBLE_DEVICES=0` / `HIP_VISIBLE_DEVICES=0`) with `-fa on` and `-lm none` (no-mmap):

1. **KV Cache & Micro-batch (`-ub`) Sweep:**
   - Always test **`f16` vs `q8_0`** (skip `q4_0` unless VRAM literally cannot fit the desired context—on AMD/Vulkan/ROCm, `q4_0` often tanks prefill).
   - **Never assume `f16` always wins:** On compressed/indexed attention models (like `qwen4exp`), `q8_0` can beat `f16` on prefill while cutting KV VRAM in half.
   - Test `-ub 512,1024,2048` with `-b 2048`.
   - **Watch for `ubatch` cliffs:** If `ub 2048` drops sharply vs `ub 1024` (e.g., 5–8x drop), sweep `768,1024,1280,1536` to pinpoint the exact peak before the cliff.
   ```bash
   llama-bench -m <model.gguf> -ngl 99 -t <threads> -b 2048 -ub 512,1024,2048 -fa on -ctk f16 -ctv f16 -lm none -p 2048 -n 128 -r 2
   llama-bench -m <model.gguf> -ngl 99 -t <threads> -b 2048 -ub 512,1024,2048 -fa on -ctk q8_0 -ctv q8_0 -lm none -p 2048 -n 128 -r 2
   ```
   *(For CPU-offloaded MoE models, add `-ot "<regex>"` and use `-p 512 -n 64 -r 1` for fast sweeps.)*
2. **Thread Sweep (CPU-Offloaded MoE Only):**
   - Test `-t <physical>, <mid>, <logical>` (e.g., `8,12,16` on an 8C/16T CPU). Pick the highest generation `t/s`.

---

## Phase 5: Speculative Decoding, Vision & Unsloth Traps

Check these common silent performance killers before finalizing the preset:

1. **DFlash / Speculative Decoding on non-CUDA GPUs:**
   - In Unsloth Desktop, `"speculative_type": "auto"` may **only auto-enable DFlash on CUDA** and silently fall back to `ngram-mod` on AMD ROCm/Vulkan (`#gen drafts = 0, #acc tokens = 0`).
   - If a `dflash-*.gguf` sidecar exists and `llama-server --help` lists `draft-dflash`, explicitly set `"speculative_type": "dflash"`.
   - If a model has native MTP (`nextn_predict_layers > 0`), keep `"speculative_type": "auto"` (or `"mtp"`).
   - If a model has neither MTP nor a draft sidecar, set `"speculative_type": "off"` to avoid useless `ngram-mod` overhead.
2. **Vision (`mmproj`) vs VRAM & DFlash:**
   - If the user is primarily doing text/code or using DFlash (whose sidecars often lack M-RoPE sections and break on images), set `"disable_vision": true` to reclaim **0.8–1.5 GiB VRAM** and unblock DFlash.
   - Note that the user can toggle Vision back ON per chat whenever they need image input.
3. **Hygiene defaults:**
   - `"n_parallel": 1` (prevents 4x KV cache allocation).
   - `"load_mode": "none"` (prevents `mmap` page-fault stalls when weights fit in memory).
   - `"ctx_checkpoints": 12` (caps host RAM checkpoint bloat).
   - `"gpu_memory_mode": "manual"`, `"gpu_layers": 99`, `"gpu_ids": [0]`.

---

## Phase 6: Save Preset & Verify in Real Logs

1. **For Unsloth Desktop users:**
   - Locate `studio.db` (Windows: `%USERPROFILE%\.unsloth\studio\studio.db`; Linux/macOS: `~/.unsloth/studio/studio.db`).
   - Update the model's entry in `app_settings` under key `openai_api_auto_switch_overrides`.
   - **Key-sync trap:** Check if both a base key (`<model_id>`) and a variant key (`<model_id>:<QUANT>`) exist in `openai_api_auto_switch_overrides`. Sync **both** so the UI doesn't fight between mismatched context/KV values.
   - Read back the saved JSON to verify integrity.
2. **For standalone `llama-server` / LM Studio users:**
   - Output the exact copy-paste `llama-server` CLI command (or LM Studio UI equivalents).
3. **Post-load verification (tell the user how to confirm):**
   - Restart Unsloth Desktop (or unload/reload the model).
   - Check the latest `llama-server` log to verify:
     - All expected layers offloaded to GPU (`offloaded X/X layers`).
     - Total GPU VRAM (`model + KV + compute`) stays below the safe ceiling (no Shared GPU Memory spill).
     - Speculative decoding shows actual accepted drafts (`Draft accepted: X / Y`) rather than `ngram-mod: #acc tokens = 0`.
     - Measured prompt eval and generation `tok/s` match the benchmark expectations.

---

## Report Template for the User

Always finish by giving the user:
1. Their detected hardware profile & safe VRAM budget.
2. A compact markdown table of the measured `llama-bench` results.
3. The exact saved preset (and *why* each non-default setting was chosen).
4. Step-by-step instructions to reload and verify on their machine.
