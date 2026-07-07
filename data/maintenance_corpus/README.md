# Maintenance corpus (DEMO / SYNTHETIC)

This folder holds the knowledge base ingested by the Maintenance RAG Engine
(TDD §4.1.8, Component 8). The bundled `.md` files are **original synthetic
text** written for this demo to exercise chunking, retrieval, and generation.

**They are not real Structural Repair Manuals and carry no airworthiness
authority.** Part numbers, torque values, and limits are illustrative only.

To use real, publicly available documents instead, drop additional `.md`, `.txt`,
or `.pdf` files in this folder and rebuild the index:

```
python -m scanner rag-ingest --config configs/demo.yaml
```

Good public sources for a real demo corpus:

- FAA AC 43.13-1B/2B — *Acceptable Methods, Techniques, and Practices* (US
  government work, public domain).
- Manufacturer training / familiarization material released publicly.

PDF ingestion requires `pypdf` (optional). Markdown/plain-text needs nothing
beyond the core install.
