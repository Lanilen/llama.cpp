---
title: Qwen3.5-0.8B Bicameral (Looper + Pantheon + Thanatos)
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
models:
  - Lanilen/qwen-3.5-0.8B-Bicameral
  - Qwen/Qwen3.5-0.8B
pinned: false
license: mit
---

# Qwen3.5-0.8B Bicameral — Live Demo

Runs the frozen `Qwen3.5-0.8B` backbone (`Q8_0` or `Q4_K_XL`) with the **Looper**, **Pantheon v2.1 + Delphi**, and **Thanatos** sidecars directly on a free Hugging Face CPU Space — exposing both an interactive chat UI and an OpenAI-compatible `/v1/chat/completions` API.
