# Local LLM Tuner — Antigravity Skill

An open-source [Google Antigravity](https://antigravity.google) skill (`SKILL.md`) that turns Antigravity into an **empirical local LLM tuner** for `llama.cpp`, **Unsloth Desktop**, and **LM Studio**.

Instead of copying random Reddit settings that weren't tested on your GPU, Antigravity audits your actual hardware, inspects the GGUF headers, runs `llama-bench` and `llama-fit-params` sweeps on your machine, catches silent performance killers, and writes the verified preset straight into your Unsloth Desktop database (`studio.db`) — or outputs exact `llama-server` / LM Studio settings.

---

## Why I Built This

Getting into local AI can feel like an insurmountable task for newcomers. The moment you try to run a model on your own PC, you're hit with a wall of jargon — quant names (`UD-Q4_K_XL`, `IQ4_XS`), KV cache types (`f16` vs `q8_0`), `n_ubatch` cliffs, MoE tensor offload regexes (`-ot`), speculative decoding (`DFlash` / `MTP`), `mmproj` VRAM overhead, and silent spills into Shared GPU Memory. Most people don't know what half of those settings mean, let alone how they interact on their specific GPU and CPU.

That's why I automated and streamlined the entire process. You shouldn't have to spend hours decoding `llama.cpp` flags or guessing why a model is crawling at 2 tokens/sec just to enjoy local AI. This skill hands all of that guesswork and benchmarking off to Antigravity so anyone — even on day one — can go from spotting a new model release to clicking **Load** with settings proven to work on their own hardware.

---

## The "Model Scout to Ready-to-Load" Workflow

You can pair this skill with a **Model Scout** (a Gemini Agent / scheduled watcher) to automate the entire lifecycle of trying new local models — so by the time you get home or sit back down at your desk, the model is already downloaded, benchmarked, and tuned.

```
[1. Model Scout]  ──▶  [2. Antigravity Downloads]  ──▶  [3. Empirical Tuning]  ──▶  [4. Preset Saved]  ──▶  [5. You Click Load]
Watches for new        Pulls the exact quant            Benchmarks KV cache,        Writes tuned config     Model is ready in
GGUF drops & picks     + sidecars (dflash/mmproj)       ubatch, threads, and        into Unsloth studio.db  Unsloth Desktop
your exact quant       for your VRAM/RAM budget         MoE -ot splits              (with key sync)         or llama-server
```

### How it works step-by-step

1. **Set up a Model Scout (Gemini Agent)**
   Configure a Gemini Agent (or recurring Antigravity `/schedule` automation) to watch Hugging Face orgs you trust (e.g., `unsloth`, `bartowski`, official model releases) for new releases that match your hardware budget (for example: *"Watch for new Qwen / Gemma / Llama GGUF releases under 14 GB for my 16 GB GPU, or MoE models under 30 GB total, and pick the best dynamic quant like `UD-Q4_K_XL` plus any `dflash` draft sidecar"*).
2. **Tell Antigravity to grab that exact quant**
   When the Scout flags a drop, just paste the repo + quant into Antigravity (even before you head home):
   > *"Download `unsloth/Model-Name-GGUF` (`UD-Q4_K_XL` + the `dflash` sidecar if it exists), tune it for my machine with `local-llm-tuner`, and save an Unsloth Desktop preset."*
3. **Antigravity benchmarks your actual hardware**
   Antigravity checks your VRAM ceiling, inspects the GGUF metadata (sliding window, Mamba/SSM hybrids, compressed KV, MTP layers), calculates optimal MoE CPU/GPU offload regexes (`-ot`) if the model is larger than VRAM, and sweeps `f16` vs `q8_0` KV cache, micro-batch (`-ub`), and thread counts with `llama-bench`.
4. **Preset saved automatically**
   Antigravity writes the winning settings into Unsloth Desktop's `studio.db` (keeping base and quant keys in sync without touching your chat templates or system prompts) and gives you a benchmark table explaining *why* each setting won.
5. **Get back to your desk and click Load**
   Open Unsloth Desktop (or restart it if it was already open) and load the model — zero guesswork, zero manual flag tweaking.

---

## Install the Skill in Antigravity

Antigravity automatically discovers skills placed in `~/.gemini/config/skills/<skill-name>/SKILL.md`.

### Option 1: Clone directly (recommended — easy to `git pull` updates)

**Windows (PowerShell):**
```powershell
git clone https://github.com/Trooper-code/local-llm-tuner "$env:USERPROFILE\.gemini\config\skills\local-llm-tuner"
```

**macOS / Linux:**
```bash
git clone https://github.com/Trooper-code/local-llm-tuner ~/.gemini/config/skills/local-llm-tuner
```

### Option 2: Download just `SKILL.md`

Save [`SKILL.md`](./SKILL.md) to:
- **Windows:** `%USERPROFILE%\.gemini\config\skills\local-llm-tuner\SKILL.md`
- **macOS / Linux:** `~/.gemini/config/skills/local-llm-tuner/SKILL.md`

*(Want it scoped to a single workspace instead of global? Put it at `.agents/skills/local-llm-tuner/SKILL.md` inside that repo.)*

---

## Setting Up Your Model Scout

Use a prompt like this in your Gemini Agent (or in Antigravity with `/schedule`) to create your personal Model Scout:

```text
Act as my Local LLM Model Scout.
My rig: [GPU & VRAM, e.g., RX 6800 XT 16GB], [System RAM, e.g., 32GB DDR5], [CPU, e.g., Ryzen 7 7800X3D].
Watch Hugging Face (especially unsloth and bartowski) for notable new GGUF model releases.

When you find a strong release:
1. Pick the exact quant that fits my safe VRAM ceiling (~14 GB for 100% GPU) OR fits comfortably in VRAM + ~75% of free RAM for MoE models.
2. Check for speculative decoding sidecars (dflash-*.gguf) or native MTP support, and note whether an mmproj vision file is present.
3. Give me a one-line handoff prompt I can paste directly into Antigravity to download that exact quant, benchmark it with local-llm-tuner, and save an Unsloth Desktop preset.
```

---

## Example Prompts for Antigravity

Once `SKILL.md` is installed, Antigravity will automatically load it whenever you ask about downloading, tuning, or troubleshooting local GGUF models.

**Full hands-off pipeline (Download + Tune + Save Preset):**
> *"Download `UD-Q4_K_XL` (and the `dflash` sidecar if available) from `<huggingface-repo-id>`, tune it for my machine, and save the Unsloth Desktop preset."*

**Tune a model you already downloaded:**
> *"Tune my `<model-name>` GGUF in Unsloth Desktop. Run `llama-bench` sweeps for KV cache and ubatch, check for DFlash/vision traps, and save the best preset to `studio.db`."*

**Fix slow speeds or VRAM spill:**
> *"My `<model-name>` is running super slow in `llama.cpp`. Check if it's spilling into Shared GPU Memory or hitting a ubatch cliff, and tune the `-ot` split if needed."*

---

## What the Skill Actually Checks

| Phase | What Antigravity Does |
| :--- | :--- |
| **0. Acquire (Optional)** | Checks disk space and VRAM/RAM fit first, then downloads *only* the requested quant shards + sidecars (no wasted bandwidth). |
| **1. Hardware Audit** | Detects discrete vs. integrated GPUs (disables iGPU splitting), sets a safe VRAM ceiling (~1.5–2 GiB reserved for OS/UI), and verifies `llama-server` isn't holding VRAM. |
| **2. GGUF Inspection** | Reads real GGUF header metadata (architecture, KV heads, sliding window, Mamba/SSM, shared/compressed KV, MTP, `mmproj` / `dflash` sidecars) instead of guessing from filenames. |
| **3. MoE Offload Split** | For oversized MoE models, runs `llama-fit-params` to keep 100% of attention/routing on GPU and offload only routed expert tensors (`-ot`) to CPU RAM. |
| **4. Empirical Sweeps** | Runs `llama-bench` across `f16` vs `q8_0` KV cache, `-ub 512/1024/2048` (catching sudden `ubatch` cliffs), and CPU thread counts for MoE models. |
| **5. Silent Trap Checks** | Catches Unsloth/AMD `speculative_type: "auto"` falling back to `ngram-mod` instead of `dflash`, reclaims 0.8–1.5 GiB by disabling unused `mmproj` vision, and sets `n_parallel: 1` + `load_mode: "none"`. |
| **6. Save & Verify** | Safely updates Unsloth's `studio.db` (syncing both base and `:QUANT` keys while preserving chat templates/system prompts) and tells you how to verify in `llama-server` logs. |

---

## Requirements

- [Google Antigravity](https://antigravity.google)
- One of: **Unsloth Desktop**, standalone **`llama.cpp`** (`llama-server`, `llama-bench`, `llama-fit-params`), or **LM Studio**
- Optional (for Phase 0 downloads): `hf` / `huggingface-cli` (`pip install huggingface_hub`)

---

## License

Open source — feel free to use, modify, and fork.
