# Aircraft External Damage Scanner — Demo

> **DEMO — NOT FOR MAINTENANCE DECISIONS.** This is an attention-directing aid,
> not an airworthiness or maintenance tool. See [docs/TDD.md](docs/TDD.md) §1.2.

Offline pipeline that ingests recorded video or image folders simulating
external aircraft cameras, detects and localizes surface damage (dents,
scratches, cracks, paint peel, missing rivets, corrosion, burn marks),
deduplicates findings across frames, assigns a coarse severity, and produces a
reviewable UI + exportable JSON/HTML report.

Full design: **[docs/TDD.md](docs/TDD.md)**.

## Architecture

```
ingest → preprocess → detect (YOLO) → post-process (NMS, dedup, severity)
       → findings store (SQLite) → report (JSON/HTML) + review UI (Streamlit)
                                 ↘ Maintenance RAG Engine (retrieve repair
                                   guidance for triggered findings → SQLite → UI)
```

Every stage exchanges plain dataclasses (`Frame`, `Detection`, `Finding`), so
the detector is swappable without touching the rest of the pipeline (TDD §4.2).

| Module | Role |
|---|---|
| [`scanner/config.py`](scanner/config.py) | YAML + pydantic config — one file drives everything (F8) |
| [`scanner/types.py`](scanner/types.py) | `Frame` / `Detection` / `Finding` contracts (§4.2) |
| [`scanner/ingest.py`](scanner/ingest.py) | video / folder / RTSP framing + sampling (F1, F2) |
| [`scanner/preprocess.py`](scanner/preprocess.py) | letterbox, normalize, optional CLAHE |
| [`scanner/detect/`](scanner/detect/) | YOLO adapter + dependency-free mock detector |
| [`scanner/postprocess.py`](scanner/postprocess.py) | NMS, cross-frame dedup, severity (F4, F5) |
| [`scanner/store.py`](scanner/store.py) | SQLite findings store (§4.1.5) |
| [`scanner/report.py`](scanner/report.py) | JSON + Jinja2 HTML report (F7, §6.2) |
| [`scanner/ui/app.py`](scanner/ui/app.py) | Streamlit review UI + guidance panel (F6, §4.1.6) |
| [`scanner/rag/`](scanner/rag/) | Maintenance RAG Engine — chunk, embed, vector store, retrieve, generate (Component 8, §4.1.8) |
| [`scanner/pipeline.py`](scanner/pipeline.py) | orchestration |

## Quick start

```bash
python -m pip install -r requirements.txt
```

> The core pipeline (config, dedup, severity, store, report, tests) runs with
> just `numpy pydantic pyyaml jinja2`. `opencv-python` is needed to decode real
> video; `ultralytics` (+ a CUDA `torch`) for the real detector; `streamlit`
> for the review UI. Without a trained model or OpenCV, the pipeline falls back
> to a deterministic **mock detector** and synthetic frames so everything still
> runs end-to-end.

### See it run with zero ML deps

```bash
python -m scanner demo --frames 20
```

Generates synthetic frames, runs the full findings pipeline, and writes a
JSON + HTML report under `reports/`.

### Scan real footage

```bash
# build two short demo clips (needs opencv-python)
python tools/make_demo_footage.py --frames 60 --out demo_footage

# scan one
python -m scanner scan --source demo_footage/damaged_walkaround.mp4 \
    --config configs/demo.yaml

# review in the browser
python -m scanner ui          # http://localhost:8000
```

`--source` also accepts an image folder or an `rtsp://` / webcam-index stream.

### Maintenance guidance (RAG)

When enabled, the scanner pairs triggered findings (default: high severity) with
the **repair procedure** for that defect — retrieved from an offline index of
maintenance manuals and shown in the UI's "📖 Maintenance Guidance" panel. This
adds expert context the vision model alone can't supply, helping offset the
scarcity of real training data (TDD §2, Component 8).

```bash
# 1. build the vector index from data/maintenance_corpus/ (one-time, offline)
python -m scanner rag-ingest --config configs/demo.yaml

# 2. (optional) sanity-check retrieval from the CLI
python -m scanner rag-query "high severity dent on aircraft fuselage skin"

# 3. scan — high-severity findings now get stored, cited guidance
python -m scanner scan --source demo_footage/damaged_walkaround.mp4
python -m scanner ui        # expand "📖 Maintenance Guidance" under a finding
```

It runs **fully offline with zero extra dependencies** by default (a
deterministic hashing embedder + numpy vector store + extractive generator that
quotes part numbers / torque specs from the corpus — it never invents them).
Opt-in accelerators are config flags in [`configs/demo.yaml`](configs/demo.yaml)
under `rag:` — `embedder: sentence-transformers`, `vector_store: faiss`, and
`generator: ollama` (a local [Ollama](https://ollama.com) LLM such as
`llama3.2:3b`, still offline). The bundled corpus is **original synthetic text**
labelled as such; drop real public-domain docs (e.g. FAA AC 43.13-1B) into
[`data/maintenance_corpus/`](data/maintenance_corpus/) and re-ingest to use them.

## CLI (TDD §6.1)

```bash
python -m scanner scan --source tail_cam.mp4 --config configs/demo.yaml
python -m scanner scan --source ./frames/ --report-out reports/
python -m scanner ui
python -m scanner train --data data/defects.yaml --epochs 100
python -m scanner demo               # synthetic smoke run, no deps
python -m scanner rag-ingest         # build the maintenance RAG index (F9)
python -m scanner rag-query "..."    # query the index from the CLI
```

## Configuration

Everything is driven by [`configs/demo.yaml`](configs/demo.yaml) (F8): model,
classes, thresholds, sampling rate, dedup, severity rules, report output. It is
validated by pydantic on load — bad configs fail fast with a clear message.

## Training (M2 / M3)

`scanner train` fine-tunes a YOLOv8/11-small model from COCO-pretrained weights
(TDD §5.1). Assemble the proxy dataset first with the scaffold in
[`tools/build_dataset.py`](tools/build_dataset.py); the class map there must
stay in sync with `model.classes` in the config. Real datasets and a GPU are
required and are **not** included.

## Tests

```bash
python -m pytest
```

Covers config validation, IoU/NMS, cross-frame dedup, severity bucketing, the
SQLite store, the report contract, the end-to-end pipeline, the **RAG engine**
(chunking, hashing embedder, numpy vector store, bbox→zone mapping, query
construction, part/torque extraction, and the pipeline trigger), and a **demo
regression set** (TDD §5.2) that pins the demo output against a golden snapshot
so model/threshold changes can't silently break it. The RAG tests run fully
offline — no FAISS, sentence-transformers, or Ollama required.

## Status vs. the TDD milestones

| Milestone | State |
|---|---|
| M1 Skeleton pipeline | ✅ end-to-end plumbing; mock detector now, YOLO adapter wired for when weights/torch are present |
| M2 Dataset assembled | 🟡 scaffold + class map ([`tools/build_dataset.py`](tools/build_dataset.py)); needs the real proxy datasets |
| M3 Fine-tuned model v0 | 🟡 `scanner train` wired to Ultralytics; needs data + GPU |
| M4 Findings layer | ✅ dedup, severity, SQLite, JSON report, passing pytest regression set |
| M5 Review UI + HTML report | ✅ Streamlit UI + Jinja2 HTML report with thumbnails |
| M6 Demo package | ✅ one-command synthetic demo, footage generator, this README |
| M7 Maintenance RAG layer | ✅ `rag-ingest`/`rag-query`, offline retrieve+extract, guidance stored + shown in UI, pytest coverage; FAISS/sentence-transformers/Ollama optional |

Not built (out of scope / needs hardware or data): actual model training,
real dataset download, GPU inference benchmarking, real (non-synthetic) manuals
in the RAG corpus.
