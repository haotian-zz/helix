# Helix — Self-Hosted GenAI Serving + RAG + Agent Platform

**Owner:** Haotian Zhu
**Created:** 2026-06-24
**Type:** Flagship open-source portfolio project (make the repo public)
**Why this exists:** demonstrate hands-on GenAI *engineering* — not API calls — for Google SWE III + Generative AI (L4 / MID) and similar roles. Assumes research publications do **not** count toward AI credibility, so this one project must carry it.

> **Principle:** ONE coherent, production-like platform — not several disconnected demos. At interview you describe a single system with real architecture, tradeoffs, and metrics.

---

## 1. What gaps this fills (from analyzing 12 real Google mid-level GenAI JDs)

| ID | JD requirement (you currently lack) | Filled by phase |
|---|---|---|
| **G1** | ML infrastructure: **model deployment + optimization** (highest-freq JD line) | Phase 0, Phase 1, Phase 7 |
| **G2** | **Training / fine-tuning / evaluating LLMs** | Phase 0 (pretrain internals), Phase 3 (eval), Phase 4 (LoRA) |
| **G3** | **Multi-modal / vision models / image-audio-video generation** | Phase 6 *(stretch)* |
| **G4** | **Retrieval / embedding / ranking** | Phase 2 |
| **G5** | **Portable, production-quality LLM system** (your AWS agent is internal) | Phase 5 (agent), Phase 7 (productionize) |
| **G7** | System-design **expression** (a public design doc grounded in real work) | Phase 7 design doc |

Already covered by the AWS triage-agent work (do not re-earn): "designing/building/deploying GenAI agents & LLM application workflows."

---

## 2. Architecture

```
                   ┌─────────────────────────────────────┐
   client / eval ──▶  FastAPI Gateway (OpenAI-compatible) │
                   │   auth · rate limit · request trace  │
                   └───────┬───────────────┬──────────────┘
                           │               │
                  ┌────────▼──────┐  ┌──────▼───────────┐
                  │  vLLM server  │  │  RAG / retrieval │
                  │  - base LLM   │  │  - embed + index │
                  │  - LoRA adapter│ │  - vector DB     │
                  │  - quantized  │  │  - reranker      │
                  └────────┬──────┘  └──────┬───────────┘
                           │                │
                  ┌────────▼────────────────▼─────────┐
                  │  Agent orchestrator (tool use)     │
                  └────────────────┬───────────────────┘
                                   │
        ┌──────────────────────────▼─────────────────────────┐
        │ Eval harness  ·  Prometheus/Grafana  ·  load test   │
        └──────────────────────────────────────────────────────┘
```

---

## 3. Tech stack

- **Serving engine:** **vLLM** — the resume-relevant choice (PagedAttention, continuous batching, OpenAI-compatible server, LoRA, quantization, tensor parallel). Mention-only alternatives: TGI, SGLang, TensorRT-LLM.
- **Base model:** Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct (fits one 24GB GPU).
- **Vector DB:** Qdrant or pgvector · **Embeddings:** BGE / sentence-transformers · **Reranker:** BGE-reranker.
- **Fine-tuning:** PEFT/LoRA (+ TRL); serve adapter through vLLM.
- **Multimodal (stretch):** Qwen2.5-VL or LLaVA via vLLM (image understanding) **or** SDXL via `diffusers` (image generation).
- **Infra:** FastAPI, Docker Compose, Prometheus + Grafana, locust/k6 for load test.

---

## 4. GPU / cost reality

vLLM needs a GPU — don't fight it on a Mac.
- Rent on demand: RunPod / Lambda / Vast.ai, A10/A100, ~$0.5–1.5/hr. One 24GB card runs an 8B model.
- Gateway / RAG / eval code is developed on CPU or a tiny model; only serving, fine-tuning, and multimodal need the GPU.
- Whole-project budget: **~$100–200** of GPU time.

---

## 5. Phased build (8 active weeks, with buffer)

🟢 Core (must finish) · 🟡 Stretch (cut first if behind)

| Phase | Weeks | Build | Frameworks | Gap | Resume bullet unlocked |
|---|---|---|---|---|---|
| **0. Foundations (from-scratch)** 🟢 | 0 (pre) | Pure-Python (no third-party libs) Transformer — pretraining + inference on Tiny Shakespeare; build the optimization ladder **L0 naive decode → L1 KV cache** (measure the speedup) as the conceptual on-ramp to vLLM | pure Python (no deps) | **G1** (understanding) + supports **G2** | "Implemented a Transformer pretraining + inference engine from scratch in pure Python (no deps); measured KV-cache speedup — grounding the production optimization work" |
| **1. Serve + optimize** 🟢 | 1–2 | vLLM serving an open LLM via OpenAI-compatible API; measure throughput/TTFT/p99 under concurrency; AWQ quantization vs baseline (latency/VRAM/quality) | vLLM, HF | **G1** | "Deployed & optimized open LLMs with vLLM; +Nx throughput, −X% p99 via continuous batching + quantization" |
| **2. Retrieval** 🟢 | 3–4 | RAG: chunk → embed → vector DB → retrieve → **rerank** → generate | sentence-transformers, Qdrant, BGE-reranker | **G4** | "Built RAG with embedding retrieval + reranking; measured recall/groundedness uplift" |
| **3. Eval harness** 🟢 | 3–4 | Reusable eval: fixed dataset; metrics = accuracy / groundedness / hallucination / p99 / $-per-1k-tok; regression + A/B across prompts/models | ragas / lm-eval-harness / custom | **G2** | "Built reusable LLM eval harness measuring groundedness, latency, cost; gated changes on regression" |
| **4. Fine-tune** 🟢 | 5–6 | LoRA fine-tune a small model on a concrete task; **serve the adapter on vLLM**; prove fine-tuned > base via the harness | PEFT/LoRA, TRL, vLLM-LoRA | **G2** | "Fine-tuned a domain model with LoRA, served via vLLM; +X% task accuracy over base" |
| **5. Agent** 🟢 | 5–6 | Agent orchestration on the gateway: tool use, retries, tracing — open-ecosystem mirror of the AWS triage agent | custom / LangGraph | **G5** | strengthens "build & deploy GenAI agents", now public & portable |
| **6. Multimodal** 🟡 | 7–8 | EITHER serve a VLM (Qwen2.5-VL/LLaVA) for image understanding OR add SDXL image generation; route through same gateway + eval | vLLM-VLM / diffusers | **G3** | "Extended platform to multimodal: served a VLM / image generation behind the same API + evals" |
| **7. Productionize** 🟢 | 7–8 (→ 9–10 buffer) | Docker Compose one-command bring-up; Prometheus+Grafana dashboard; **load test → one latency/cost/quality tradeoff chart**; README + architecture/design doc | Docker, Prometheus, Grafana, locust | **G1/G5/G7** | production judgment + a public system-design artifact |

**Core path = Phases 0–5, 7. Stretch = Phase 6.** If behind: cut multimodal (G3) → then trim fine-tuning depth (keep a minimal LoRA) → never cut the vLLM serving core (G1).

> **Phase 0 is a reference / teaching implementation, not part of the production serving path.** It exists to prove (and let me *explain*) the internals that vLLM optimizes — forming the **L0 (naive) → L1 (KV cache) → L2 (vLLM: PagedAttention + continuous batching)** optimization ladder into Phase 1. The production path remains vLLM; Phase 0 is the coherent on-ramp, not a competing demo.

> **Phase 7 optional hardening (LOW PRIORITY — nice-to-have, cut freely if behind):**
> - GitHub Actions CI (lint + eval regression gate)
> - K8s `Deployment` + `Service` manifest (even just running locally on `kind`)
> - `/healthz` + `/readyz` probes + graceful shutdown
>
> These nudge the platform toward a real production service. They are explicitly *not* on the core path — the honest "production gap analysis" in the design doc carries more interview weight than actually implementing them.

### Milestones
- **Pre (W0):** From-scratch pure-Python core + measured KV-cache speedup → LLM inference internals understood; conceptual on-ramp to G1.
- **End W2:** vLLM serving + benchmark done → G1 demonstrable.
- **End W5:** RAG + eval harness working → G4 + G2(eval) demonstrable.
- **End W6:** LoRA fine-tune served → G2(fine-tune) demonstrable.
- **End W8:** Core feature-complete (multimodal optional).
- **End W10:** Repo public + architecture/design doc written.

---

## 6. Knowledge to learn *while building* (in the order you'll hit it)

1. LLM inference internals: KV cache, PagedAttention, continuous batching, quantization (AWQ/GPTQ) — core vLLM interview fodder.
2. Transformer/attention basics: tokens, context window, embeddings — enough to explain, not derive.
3. RAG: chunking strategies, embedding vs reranker, recall vs precision.
4. Fine-tuning: full FT vs LoRA/QLoRA; when to fine-tune vs RAG vs prompt.
5. Evaluation: why LLM eval is hard, groundedness/hallucination metrics, LLM-as-judge pitfalls.
6. (Multimodal) how a VLM encodes images into the token stream — intuition only.

---

## 7. Headline resume bullet (mirror JD wording)

> **Implemented a Transformer pretraining + inference engine from scratch in pure Python (no deps)** to ground the optimization work, then built **Helix**, a self-hosted GenAI serving platform: deployed and optimized open-source LLMs with **vLLM** (continuous batching + AWQ quantization, ~Nx throughput / −X% p99), **fine-tuned** a domain model with **LoRA**, served behind an OpenAI-compatible API with **RAG retrieval/reranking** and a reusable **evaluation harness** measuring groundedness, latency, and cost. [+ multimodal clause if Phase 6 done]

---

## 8. Relationship to the rest of the prep

This project is one track of a broader 3-month plan (DSA, system design, resume/behavioral) that lives in the **`career/interview-prep/`** repo. This `PLAN.md` is the authoritative spec for the *project itself*; the schedule there shows how project weeks interleave with coding-interview and system-design prep.

### Next steps
- [ ] Pick model + GPU host (suggest Qwen2.5-7B on RunPod) and the fine-tuning task/dataset.
- [ ] `git init` this repo and scaffold the directory structure per the architecture above.
- [ ] Start Phase 1.
