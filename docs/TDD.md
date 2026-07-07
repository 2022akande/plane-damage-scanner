# Technical Design Document: Aircraft External Damage Scanner

| | |
|---|---|
| **Status** | Draft |
| **Author** | Edward Akande |
| **Created** | 2026-06-12 |
| **Updated** | 2026-06-29 — added Component 8: Maintenance RAG Engine (F9–F10, N6, §5.3, D6–D7, M7) |
| **Scope** | Demo / proof-of-concept |

---

## 1. Overview

Modern commercial aircraft carry external cameras (tail-mounted, belly, wing-root, and gear-bay cameras used for taxi assistance and passenger entertainment). This project uses imagery from those cameras — or stand-in footage that approximates them — to automatically scan the hull and engine nacelles for surface damage: dents, scratches, cracks, paint peel, missing rivets, lightning-strike burns, and corrosion.

The end vision is a system that runs during taxi/pre-flight and flags candidate damage regions for maintenance review. **This document covers the demo only**: an offline pipeline running on a single desktop PC that ingests recorded video or still images, detects and localizes surface damage, and presents results in a simple review UI with an exportable report.

### 1.1 Goals (demo)

- Ingest video files or image folders simulating external camera feeds.
- Detect and localize surface damage with bounding boxes, class labels, and confidence scores.
- Assign a coarse severity tier (low / medium / high) per detection.
- Present results in a reviewable UI: annotated frames, detection list, filterable by class/confidence.
- Export a findings report (JSON + HTML) per scan session.
- Run the full pipeline locally on the target hardware (Section 7) at usable speed — near-real-time on video is a stretch goal, not a requirement.

### 1.2 Non-goals (demo)

- Certification, airworthiness compliance, or any regulatory claims (EASA/FAA). This is explicitly **not** a maintenance decision tool yet — it is an attention-directing aid.
- Live integration with actual aircraft camera buses (ARINC 818 etc.).
- Sub-millimeter metrology (crack depth, dent depth measurement). 2D detection only.
- 3D hull mapping / digital-twin localization of damage onto an aircraft model.
- Multi-aircraft fleet management, user accounts, or cloud deployment.

---

## 2. Background and the Data Problem

This is the hard part of the project, so it gets its own section.

**Real external-camera footage of damaged aircraft is effectively unavailable** to us: airlines don't publish it, damage events are rare, and tail-camera feeds are proprietary. The demo therefore uses proxy data, in descending order of preference:

1. **Public aircraft skin-defect datasets.** Several labeled datasets exist of close-up fuselage/skin defects (dents, scratches, missing paint, rivet damage), e.g. aircraft skin defect sets hosted on Roboflow Universe and Kaggle, and academic sets from drone-based aircraft inspection research. These are close-up ground-inspection photos, not tail-camera frames — the viewing angle and distance differ, and we accept that gap for the demo.
2. **General surface-defect datasets for pre-training/augmentation.** NEU-DET (steel surface defects), DAGM 2007, and similar industrial sets to improve the model's general notion of "surface anomaly."
3. **Synthetic augmentation.** Compositing defect crops onto clean fuselage imagery, plus standard augmentation (perspective warp to simulate camera angle, motion blur, exposure shifts to simulate outdoor conditions).
4. **Stock/scraped footage of aircraft exteriors** (taxi videos, walkaround videos) as *clean negative* footage and as realistic demo input — the model runs over it and should produce few/no false positives; we can composite synthetic damage onto select frames to create demo "positive" sequences.

**Implication:** demo accuracy numbers will not transfer to real tail-camera deployment. The TDD treats the model as swappable (Section 5) so that when representative data becomes available, only the training data changes — not the architecture.

---

## 3. Requirements

### 3.1 Functional

| ID | Requirement |
|----|-------------|
| F1 | Accept input as: a video file (mp4/avi), a folder of images, or a webcam/RTSP stream (to fake a "live" camera in the demo). |
| F2 | Sample video at a configurable frame rate (default 2 fps for scanning; full fps not required). |
| F3 | Detect damage instances with class, bounding box, and confidence. Initial classes: `dent`, `scratch`, `crack`, `paint_peel`, `missing_rivet`, `corrosion`, `burn_mark`. Class list is config-driven and follows whatever the chosen dataset supports. |
| F4 | Deduplicate detections across consecutive frames (same defect seen in many frames = one finding). |
| F5 | Assign severity per finding from a simple heuristic (class × relative size × confidence). |
| F6 | Display annotated output in a local web UI; allow filtering by class, severity, confidence threshold. |
| F7 | Export a scan report: JSON (machine-readable findings) and HTML (human-readable with thumbnails). |
| F8 | All thresholds (confidence, NMS, sampling rate, severity rules) configurable via a single YAML config file. |
| F9 | Ingest a corpus of maintenance documents (SRM / AC 43.13-1B, as `.md`/`.txt`/`.pdf`) into an offline vector index via one command (`rag-ingest`). |
| F10 | For findings matching a configurable trigger (default: severity = high), retrieve relevant repair guidance and store a summary (repair steps, part numbers, torque specs, source citations) against the `finding_id`; surface it in the Review UI and JSON. RAG is config-gated and defaults off in the base config. |

### 3.2 Non-functional

| ID | Requirement |
|----|-------------|
| N1 | Entire pipeline runs offline on the target machine (Section 7); no cloud dependency at inference time. |
| N2 | Throughput ≥ 10 inferred frames/sec at 640×640 on the GPU (comfortable for 2 fps sampling of multiple feeds). |
| N3 | Cold start to first result < 30 s. |
| N4 | Training (fine-tuning) must complete overnight (< 8 h) on the local GPU. |
| N5 | Python-only stack; reproducible via `requirements.txt` + pinned versions. |
| N6 | The RAG engine runs **fully offline** (extends N1): retrieval and generation must complete with no network and no cloud LLM. Heavy components (FAISS, neural embedders, a local LLM) are optional accelerators, never hard requirements; the default path is dependency-light and CPU-only so it never contends with YOLO for the 6 GB VRAM. |

---

## 4. System Architecture

```
                ┌────────────────────────────────────────────────────┐
                │                    Demo Machine                     │
                │                                                    │
 video file ──▶ │  ┌──────────┐   ┌─────────────┐   ┌─────────────┐  │
 image folder ─▶│  │ Ingestion │──▶│ Preprocess  │──▶│  Detector   │  │
 RTSP/webcam ─▶ │  │ & framing │   │ resize/norm │   │ YOLO (GPU)  │  │
                │  └──────────┘   └─────────────┘   └──────┬──────┘  │
                │                                          │         │
                │                                          ▼         │
                │  ┌──────────┐   ┌─────────────┐   ┌─────────────┐  │
                │  │ Report   │◀──│  Findings   │◀──│ Post-process│  │
                │  │ JSON/HTML│   │  store      │   │ dedupe, sev.│  │
                │  └──────────┘   │  (SQLite)   │   └─────────────┘  │
                │                 └──┬──────┬───┘                    │
                │            finding │      ▼                        │
                │            trigger │ ┌─────────────┐               │
                │                    │ │  Review UI  │ (localhost)   │
                │                    ▼ └──────▲──────┘               │
                │   ┌────────────────────┐    │ guidance             │
                │   │  Maintenance RAG    │────┘                     │
                │   │  Engine (Comp. 8)   │                          │
                │   │  query→retrieve→gen │                          │
                │   └─────────┬──────────┘                          │
                │             ▼                                      │
                │   ┌────────────────────┐  ┌──────────────────┐    │
                │   │ Vector index (FAISS │  │ Corpus: SRM /    │    │
                │   │  / numpy, offline)  │◀─│ AC 43.13-1B docs │    │
                │   └────────────────────┘  └──────────────────┘    │
                │             ▲ optional local LLM (Ollama)          │
                └────────────────────────────────────────────────────┘
```

### 4.1 Components

1. **Ingestion** — OpenCV `VideoCapture` abstraction over file / folder / RTSP. Emits frames tagged with source ID and timestamp. Frame sampler drops to the configured scan rate.
2. **Preprocessing** — letterbox resize to model input (640×640), normalization. Optional CLAHE contrast enhancement for poorly lit footage (config flag).
3. **Detector** — single-stage object detector (Section 5). Runs on CUDA. Returns per-frame detections.
4. **Post-processing** — confidence + NMS filtering, then cross-frame deduplication: detections in consecutive frames with high IoU (after optical-flow or simple positional matching) merge into one *finding* keeping the best-confidence crop. Severity heuristic: `severity = f(class_weight × bbox_area_ratio × confidence)` with thresholds in config — crude, but demo-honest and easy to explain.
5. **Findings store** — SQLite database: scan sessions, findings, and paths to saved evidence crops/frames on disk. No server database needed.
6. **Review UI** — lightweight local web app (FastAPI backend + simple HTML/JS frontend, or Streamlit for fastest path — see Decision D3). Shows annotated frames, finding gallery, filters, and a "mark as reviewed / false positive" toggle (stored back to SQLite; doubles as label-correction data for retraining).
7. **Report exporter** — Jinja2-templated HTML + raw JSON dump per session.
8. **Maintenance RAG Engine** — retrieval-augmented repair guidance for findings
   (see §5.3). When a finding is persisted, a trigger (config-driven, by
   severity) builds a textual query from the finding (class × severity × a
   coarse bbox→zone hint), retrieves matching chunks from an offline vector
   index of ingested maintenance manuals (SRMs, FAA AC 43.13-1B), and generates
   a repair summary with part numbers and torque specs. The guidance is stored
   as JSON against the `finding_id` in SQLite and shown in a collapsible
   "📖 Maintenance Guidance" panel in the Review UI (F6). Rationale: real
   external-camera training data is scarce (§2); pairing each detection with the
   *written* procedure for that defect adds expert context the vision model
   alone cannot supply, without any new labelled imagery. The engine is built
   from swappable parts behind plain-dataclass contracts (mirroring §4.2): a
   text **embedder**, a **vector store**, and an answer **generator**, each with
   a zero-dependency offline default and an optional accelerator (see §5.3, §8).

### 4.2 Data flow contract

Between every stage the unit of exchange is a plain dataclass (`Frame`, `Detection`, `Finding`) — no framework types cross stage boundaries. This keeps the detector swappable (Ultralytics today, ONNX Runtime or TensorRT later) without touching ingestion or UI.

---

## 5. Model Design

### 5.1 Choice: fine-tuned YOLO (Ultralytics), small variant

- **Architecture:** YOLOv8s / YOLO11s (small). Rationale: best-in-class tooling, trains and runs comfortably in 6 GB VRAM, strong small-object performance at 640px, trivial export paths (ONNX/TensorRT).
- **Training:** start from COCO-pretrained weights, fine-tune on the assembled defect dataset (Section 2). Batch size 8–16 at 640×640 fits the 1660 SUPER. Mixed precision is **limited** on the 1660 SUPER (Turing without tensor cores — FP16 works but gains are modest); train FP32 if AMP is unstable.
- **Classes:** driven by dataset availability; merge rare classes (e.g. `burn_mark` → `corrosion`-like "surface discoloration") rather than train on <100 examples.
- **Anomaly-detection fallback (stretch):** if labeled data proves too thin, a PatchCore/PaDiM-style anomaly model trained only on *clean* fuselage imagery flags "anything unusual" without class labels. Lower precision, but data-cheap. Keep as a branch, not the mainline.

### 5.2 Evaluation

- Hold out 15% of labeled data as a test split, stratified by class.
- Primary metric: **mAP@0.5** per class; secondary: recall at the deployed confidence threshold (for a safety screening tool, missed damage is worse than false alarms — tune threshold for recall, let humans dismiss false positives in the UI).
- A fixed *demo regression set*: ~50 frames with known expected findings, run by a pytest suite so model or threshold changes can't silently break the demo.

### 5.3 Maintenance RAG Engine (Component 8)

The engine is a classic retrieve-then-generate pipeline, deliberately built so
every heavy piece has a deterministic, offline default (N6) and an opt-in
accelerator selected from config:

| Stage | Offline default (no extra deps) | Optional accelerator | Config key |
|---|---|---|---|
| **Chunking** | `RecursiveCharacterTextSplitter` (own impl), `chunk_size`/`chunk_overlap` over heading-anchored sections | — | `rag.chunk_size`, `rag.chunk_overlap` |
| **Embedding** | `HashingEmbedder` — deterministic hashed bag-of-words, L2-normalized, sublinear TF | `sentence-transformers` (e.g. `all-MiniLM-L6-v2`) | `rag.embedder` |
| **Vector store** | `NumpyVectorStore` — brute-force cosine over a unit-norm matrix (µs at demo scale) | FAISS (`IndexFlatIP`), same on-disk format | `rag.vector_store` |
| **Generation** | `ExtractiveGenerator` — pulls summary + part numbers + torque specs *out of the retrieved text* with regexes; never hallucinates | local **Ollama** LLM (`llama3.2:3b`/`mistral:7b`), grounded in the retrieved chunks | `rag.generator` |

**Query construction.** A finding becomes a natural-language query, e.g. *"Repair
procedure for a high-severity dent on aircraft fuselage skin located at wing
root."* Class names are humanized; the zone hint comes from a coarse 3×3
bbox→zone grid (`scanner/rag/zones.py`) — an explainable positional heuristic,
not true 3D localization (a non-goal, §1.2).

**Why a hashing embedder as the default.** It needs no model download, no torch,
and no VRAM; it is *deterministic*, so guidance is reproducible under the same
regression discipline as detection (§5.2); and on a small, lexically rich corpus
of structured maintenance text, lexical overlap retrieves the right procedure.
When semantic recall matters, flip `rag.embedder` to `sentence-transformers` and
re-ingest — the on-disk index format is shared.

**Why a local LLM is optional, not default.** On the 6 GB target (§7) the LLM
would contend with YOLO for VRAM, so the offline default *extracts* rather than
*generates* — which is also the honest choice (§10): part numbers and torque
specs are quoted from the corpus, not invented. When Ollama is available the LLM
only rewrites the prose; the structured fields are still extracted, so it cannot
fabricate a torque value. The engine probes Ollama once and silently falls back
to extraction if it is unreachable.

**Resourcing on the target hardware.** The default path is CPU-only and adds no
VRAM pressure. If the optional LLM is enabled it should be run asynchronously /
queued relative to the scan, or offloaded to CPU, so YOLO inference (N2) is
never starved.

---

## 6. Interfaces

### 6.1 CLI

```
python -m scanner scan --source tail_cam.mp4 --config configs/demo.yaml
python -m scanner scan --source ./frames/ --report-out reports/
python -m scanner ui                      # launch review UI on localhost:8000
python -m scanner train --data data/defects.yaml --epochs 100
python -m scanner rag-ingest              # build the maintenance RAG index (F9)
python -m scanner rag-query "high severity dent on fuselage skin"
```

### 6.2 Findings JSON (report contract)

```json
{
  "session_id": "2026-06-12T14-03-22_tailcam",
  "source": "tail_cam.mp4",
  "model": {"name": "yolo11s-defect", "version": "0.3.0", "conf_threshold": 0.35},
  "findings": [
    {
      "id": "f-0017",
      "class": "dent",
      "severity": "medium",
      "confidence": 0.81,
      "first_seen_ts": 12.5,
      "last_seen_ts": 14.0,
      "bbox_xyxy": [412, 220, 470, 268],
      "evidence_crop": "evidence/f-0017.jpg",
      "review_status": "unreviewed"
    }
  ]
}
```

### 6.3 Maintenance guidance (RAG contract)

Stored as JSON against the `finding_id` in the `guidance` table and rendered in
the UI's "📖 Maintenance Guidance" panel (F10). `part_numbers` and `torque_specs`
are **extracted from the cited corpus text**, not generated, so they cannot be
hallucinated regardless of which generator is used.

```json
{
  "finding_id": "f-0017",
  "query": "Repair procedure for a high-severity dent on aircraft fuselage skin located at mid fuselage side / wing root",
  "zone": "mid fuselage side / wing root",
  "generator": "extractive",
  "repair_summary": "Sharp dents deeper than the allowable ratio are treated as a crack origin ...",
  "part_numbers": ["NAS1097AD4", "DBL-2024-T3-040", "PR-1440"],
  "torque_specs": ["20–25 in-lb"],
  "references": ["srm_metallic_skin.md — 51-10-00 Dents in Pressurized Fuselage Skin"],
  "retrieved": [{"source": "srm_metallic_skin.md", "section": "...", "score": 0.42, "text": "..."}],
  "disclaimer": "DEMO — NOT FOR MAINTENANCE DECISIONS"
}
```

---

## 7. Hardware Constraints and Performance Budget

Target machine (the only deployment target for the demo):

| Component | Spec | Implication |
|---|---|---|
| CPU | Intel i5-9400F (6C/6T, 2.9 GHz) | Fine for decode + pre/post-processing of a few streams; keep heavy augmentation off the hot path. |
| GPU | GTX 1660 SUPER, **6 GB VRAM** | Hard ceiling on model size. YOLO *s* variants train (batch ≤16 @ 640) and infer well; *m* variants infer fine but train tightly. No tensor cores → modest FP16 gains; expect ~60–100 FPS inference for an *s* model at 640, far above the N2 requirement. |
| RAM | 16 GB | Cache frames in bounded queues, not whole videos in memory. |
| Storage | 954 GB SSD | Plenty for datasets (<20 GB), evidence crops, and reports. |
| OS | Windows 10 64-bit | Use PyTorch CUDA wheels for Windows; pin a CUDA version known to support Turing (any current release does). No WSL dependency. |

Performance budget per frame (target, 640×640): decode+preprocess ≤ 10 ms (CPU), inference ≤ 15 ms (GPU), postprocess ≤ 5 ms → comfortably supports stretch-goal real-time on a single feed.

---

## 8. Technology Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11 | Ecosystem; team familiarity. |
| Detection | Ultralytics (YOLOv8/11) | Tooling, training loop, export, license acceptable for a demo (AGPL — revisit before commercialization, see D2). |
| Vision/IO | OpenCV | Decode, resize, drawing. |
| UI | Streamlit (demo) → FastAPI+JS if it outgrows it | Fastest path to a credible review UI. |
| Store | SQLite + files on disk | Zero-ops, single machine. |
| Config | YAML + pydantic validation | One file drives the whole pipeline (F8). |
| Reports | Jinja2 → HTML, stdlib `json` | Simple, dependency-light. |
| RAG retrieval | Hashing/numpy default; FAISS + sentence-transformers optional | Offline, zero-dep default (N6); accelerators are drop-in via config (D6). |
| RAG generation | Extractive default; Ollama (`llama3.2:3b`/`mistral:7b`) optional | Local-only LLM keeps it offline (N1/N6); extraction default avoids hallucination and VRAM contention (D7). |
| Tests | pytest (+ demo regression set, Section 5.2) | |

---

## 9. Key Decisions

| ID | Decision | Alternatives considered | Rationale |
|---|---|---|---|
| D1 | Supervised detection (YOLO) as mainline; anomaly detection as fallback | Anomaly-only (PatchCore); segmentation (Mask R-CNN) | Labeled proxy datasets exist; boxes are enough for "look here"; segmentation costs more annotation and VRAM for little demo value. |
| D2 | Ultralytics despite AGPL | MMDetection, plain torchvision | Demo speed trumps license purity now; the dataclass contract (4.2) keeps the detector swappable if AGPL becomes a problem. **Flagged for revisit before any commercial use.** |
| D3 | Streamlit UI for v0 | FastAPI + React | One person, demo deadline; Streamlit gets gallery+filters in a day. Findings store is UI-agnostic so this is reversible. |
| D4 | Offline/recorded footage as primary input mode | Live RTSP-first | Real camera feeds are unavailable; recorded mode is also what makes the demo repeatable. RTSP kept as a thin adapter to show the "live" story. |
| D5 | Cross-frame dedup via IoU matching, not a tracker | ByteTrack/DeepSORT | At 2 fps scan rate on a slowly-panning camera, simple IoU matching suffices; a full tracker is added complexity with no demo payoff. |
| D6 | RAG layer to add maintenance context, with offline defaults | No RAG (vision only); cloud LLM/embedding API | Scarce vision training data (§2) is partly offset by pairing detections with the *written* procedure — no new labelled imagery needed. A cloud API would violate N1; hence a hashing embedder + numpy store default, FAISS/sentence-transformers as opt-in. Swappable behind dataclass contracts, like the detector (D2). |
| D7 | Extractive generation by default; local LLM optional | LLM-always (Ollama) | On 6 GB VRAM the LLM contends with YOLO; extraction is CPU-only and, more importantly, *honest* — part numbers and torque specs are quoted from the corpus, never invented (mitigates the airworthiness-misuse risk, §10). The LLM, when present, only rewrites prose; structured fields stay extracted. |

---

## 10. Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Proxy data doesn't resemble tail-camera viewpoint → model looks bad on realistic footage | High | High | Perspective/distance augmentation; composite defects onto real walkaround footage for the demo reel; set stakeholder expectations explicitly (Section 2). |
| Class imbalance (few `crack`/`burn` examples) | High | Medium | Merge rare classes; oversample; report per-class metrics so weakness is visible, not hidden. |
| False-positive storms on textured surfaces (rivets lines, panel seams, reflections) | Medium | Medium | Hard-negative mining from clean footage (Section 2 item 4); confidence threshold tuned on clean-footage FP rate. |
| 6 GB VRAM blocks training config | Medium | Low | Stick to *s* models, batch 8, 640px; gradient accumulation if needed. |
| Demo overscope (live streams, 3D mapping creep) | Medium | Medium | Non-goals section is the contract; stretch items live behind config flags. |
| Anyone treats demo output as airworthiness guidance | Low | Severe | Watermark all reports "DEMO — NOT FOR MAINTENANCE DECISIONS"; state it in the UI footer. |
| RAG surfaces a plausible-but-wrong repair procedure (LLM hallucination) | Medium | Severe | Extractive default never invents part numbers/torque specs (D7); every guidance cites its source chunks; the DEMO disclaimer is carried into the guidance payload and shown in the UI panel. The bundled corpus is explicitly synthetic and labelled as such. |
| Retrieval returns an irrelevant procedure (wrong defect class/zone) | Medium | Medium | Query encodes class + severity + zone; references are shown so a reviewer sees *why* a procedure was retrieved; corpus is curated per defect class. Swap to a semantic embedder (D6) if lexical recall proves weak. |
| Corpus licensing / provenance (using real SRM text) | Medium | Medium | Default corpus is original synthetic text; for real use, prefer public-domain sources (FAA AC 43.13-1B) and track provenance per document. |

---

## 11. Milestones

| # | Milestone | Exit criteria |
|---|---|---|
| M1 | Skeleton pipeline | Video in → pretrained COCO YOLO → annotated video out. Proves the plumbing end-to-end. |
| M2 | Dataset assembled | Proxy datasets downloaded, unified into one YOLO-format dataset with config-driven class map; train/val/test splits committed as manifests. |
| M3 | Fine-tuned model v0 | mAP@0.5 reported per class on held-out split; model beats "pretrained, zero-shot" baseline. |
| M4 | Findings layer | Dedup, severity, SQLite store, JSON report passing the pytest regression set. |
| M5 | Review UI + HTML report | A non-developer can run one command on a video and review findings in the browser. |
| M6 | Demo package | Scripted demo: clean footage (few FPs) + composited-damage footage (detections), README with one-command setup. |
| M7 | Maintenance RAG layer | `rag-ingest` builds an offline index from the corpus; high-severity findings get stored, cited repair guidance; UI shows the "📖 Maintenance Guidance" panel; pytest covers chunking, retrieval, extraction, and the pipeline trigger. Optional FAISS/sentence-transformers/Ollama enabled by config flags only. |

---

## 12. Future Work (post-demo)

- Real data partnership: capture from actual tail/belly cameras; re-train and re-baseline.
- Localization of findings onto an aircraft zone map (and eventually a 3D model).
- Tracking-based dedup for higher frame rates and faster camera motion.
- TensorRT/ONNX export path for embedded deployment (edge box on aircraft).
- Active learning loop: UI "false positive / confirmed" toggles feed retraining.
- Regulatory framing: position as inspection *aid* and study EASA/FAA guidance on ML-based inspection tooling.
- RAG maturation: ingest real public manuals (AC 43.13-1B), switch to a semantic embedder + FAISS, add reranking and table-aware parsing for torque/part tables, and evaluate retrieval quality (recall@k) on a curated query set. Map the bbox→zone heuristic onto the future aircraft zone map for true zone-scoped retrieval.
