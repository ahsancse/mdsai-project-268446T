# Fine-tuned models (versioned)

The adapters the systems in this repository load. Weights (`adapters.safetensors`) are stored with Git LFS: install
it once (`brew install git-lfs && git lfs install`) before cloning, or run `git lfs pull` in an existing clone.
Each folder holds the weights, `adapter_config.json`, `lora_config.yaml` and the training record (`train_meta.json`,
`train.log`). The folder names are the names the configuration uses (`configs/extractor.yaml`,
`configs/local_models.yaml`), so a clone with the weights runs `final/chat-system/run_chat.sh` directly.

| Folder | Version | Role | Base model (downloaded on first use) | Weights | SHA-256 of `adapters.safetensors` |
|---|---|---|---|---|---|
| `extractor_lora_r6_q35_4b/` | v1.0 | Request reader of the selected system (`M6_r`) | Qwen3.5-4B, 4-bit (MLX) | 130 MB | `cf20820677dbbc3e9dcd8b20f8d8e53a46c271f62e0cebc6927dae42182400f2` |
| `extractor_lora_distil_v4_si/` | v1.0 | Request reader trained with Sinhala and Singlish rows (`M_slm_si_final`) | Qwen2.5-0.5B-Instruct, 4-bit (MLX) | 35 MB | `06d0a6d3f1da6aa4949b8aadddebef757cd9fcae52b2504fae44f726af49f22a` |
| `extractor_lora_distil_v3/` | v1.0 | Request reader of the Milestone 2 pipeline (`M_slm_final`) | Qwen2.5-0.5B-Instruct, 4-bit (MLX) | 35 MB | `abb00b55790c98038850bff983d992e0728820da2f15193c1112c7d5572d15f4` |
| `extractor_lora_local_v5b/` | v1.0 | Request reader for the local context: modelled local requests and follow-up fragments (round 10b; `M10_v5b`, chat system `M10b_final`) | Qwen2.5-0.5B-Instruct, 4-bit (MLX) | 35 MB | `328cde8439ff99a26df3ae54acc33f84f2a10e3e133a796a2bf5f2009e59af5c` |
| `extractor_lora_local_v5/` | v1.0 | Request reader trained with requests modelled for the Sri Lankan context (round 10; `M10_v5`) | Qwen2.5-0.5B-Instruct, 4-bit (MLX) | 35 MB | `64f13bc7c6406258c3acda5dee55e2da338e0682cee58ef0da7ef9c64c151e2f` |
| `writer_lora_v1/` | v1.0 | Explanation writer, fine-tuned (round 8); opt-in mode `WRITER=finetuned` | Qwen2.5-1.5B-Instruct, 4-bit (MLX) | 74 MB | `68c51e9645184680aed4f9f7a7e80724f6a2f194fd7ae7609e3ec7a97c2fd643` |

Version history
- **v1.0** (2026-11-30, readers; 2026-12-22, writer): the adapters evaluated in the final report. The writer was trained on
  `data/training/writer_distil_v1` and is not the default: it missed the pre-registered trust rule narrowly
  (`results/round_8/decision.json`). The 4B reader is the checkpoint at 800 of 1,000
  planned optimiser steps (training resumed once; see the report, Section 4.4, and `train_meta.json`).

A new version gets a new row here and a new folder name suffix only when its evaluation is in `results/`; superseded
adapters and intermediate checkpoints are not kept in the repository.
