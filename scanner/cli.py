"""Command-line interface (TDD §6.1).

    python -m scanner scan --source tail_cam.mp4 --config configs/demo.yaml
    python -m scanner scan --source ./frames/ --report-out reports/
    python -m scanner ui                      # launch review UI on localhost
    python -m scanner train --data data/defects.yaml --epochs 100
    python -m scanner demo                     # synthetic end-to-end smoke run
    python -m scanner rag-ingest               # build the maintenance RAG index
    python -m scanner rag-query "high severity dent on fuselage skin"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

_DEFAULT_CONFIG = "configs/demo.yaml"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="scanner",
                                     description="Aircraft external damage scanner (demo)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="scan a video/folder/stream for damage")
    p_scan.add_argument("--source", required=True,
                        help="video file, image folder, or RTSP/webcam URL")
    p_scan.add_argument("--config", default=_DEFAULT_CONFIG)
    p_scan.add_argument("--report-out", default=None,
                        help="override report output directory")

    p_ui = sub.add_parser("ui", help="launch the Streamlit review UI")
    p_ui.add_argument("--config", default=_DEFAULT_CONFIG)
    p_ui.add_argument("--port", type=int, default=8000)

    p_train = sub.add_parser("train", help="fine-tune the YOLO detector")
    p_train.add_argument("--data", required=True, help="ultralytics dataset yaml")
    p_train.add_argument("--config", default=_DEFAULT_CONFIG)
    p_train.add_argument("--epochs", type=int, default=100)

    p_demo = sub.add_parser("demo", help="run a synthetic end-to-end scan (no deps)")
    p_demo.add_argument("--config", default=_DEFAULT_CONFIG)
    p_demo.add_argument("--frames", type=int, default=20)

    p_ingest = sub.add_parser("rag-ingest",
                              help="build the maintenance RAG vector index")
    p_ingest.add_argument("--config", default=_DEFAULT_CONFIG)
    p_ingest.add_argument("--corpus", default=None,
                          help="override rag.corpus_dir")

    p_query = sub.add_parser("rag-query",
                             help="query the RAG index from the command line")
    p_query.add_argument("text", help="free-text query")
    p_query.add_argument("--config", default=_DEFAULT_CONFIG)
    p_query.add_argument("--top-k", type=int, default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "scan":
            return _cmd_scan(args)
        if args.command == "ui":
            return _cmd_ui(args)
        if args.command == "train":
            return _cmd_train(args)
        if args.command == "demo":
            return _cmd_demo(args)
        if args.command == "rag-ingest":
            return _cmd_rag_ingest(args)
        if args.command == "rag-query":
            return _cmd_rag_query(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _load_config(path: str):
    from .config import AppConfig
    return AppConfig.load(path)


def _cmd_scan(args) -> int:
    from .pipeline import run_scan

    cfg = _load_config(args.config)
    seen = {"n": 0}

    def progress(n: int, total: Optional[int]) -> None:
        seen["n"] = n
        end = "\n" if total and n >= total else "\r"
        print(f"  scanned {n} frame(s)...", end=end, flush=True)

    result = run_scan(args.source, cfg, report_out=args.report_out,
                      progress=progress)
    print()
    print(f"session   : {result.session_id}")
    print(f"model     : {result.model_name} v{result.model_version}")
    print(f"frames    : {result.frame_count}")
    print(f"findings  : {len(result.findings)}")
    for sev in ("high", "medium", "low"):
        n = sum(1 for f in result.findings if f.severity == sev)
        if n:
            print(f"  {sev:<7}: {n}")
    if result.guidance_count:
        print(f"guidance  : {result.guidance_count} finding(s) with RAG "
              f"maintenance guidance")
    print(f"report    : {result.reports['html']}")
    print(f"           {result.reports['json']}")
    return 0


def _cmd_demo(args) -> int:
    """Synthetic, dependency-free smoke test of the whole pipeline."""
    from .ingest import SyntheticSource
    from .pipeline import run_scan

    cfg = _load_config(args.config)
    src = SyntheticSource(count=args.frames, cfg=cfg.ingest)
    result = run_scan("synthetic", cfg, frame_source=src)
    print(f"[demo] {result.frame_count} synthetic frames -> "
          f"{len(result.findings)} findings")
    print(f"[demo] report: {result.reports['html']}")
    return 0


def _cmd_rag_ingest(args) -> int:
    from .rag import build_index

    cfg = _load_config(args.config)
    rag_cfg = cfg.rag
    if args.corpus:
        rag_cfg = rag_cfg.model_copy(update={"corpus_dir": args.corpus})
    print(f"ingesting corpus '{rag_cfg.corpus_dir}' "
          f"(embedder={rag_cfg.embedder}, store={rag_cfg.vector_store}) ...")
    n = build_index(rag_cfg)
    print(f"indexed {n} chunk(s) -> {rag_cfg.index_path}.npz / .json")
    return 0


def _cmd_rag_query(args) -> int:
    from .config import RagConfig
    from .rag.embed import build_embedder
    from .rag.vectorstore import NumpyVectorStore, load_store

    cfg = _load_config(args.config)
    rag_cfg: RagConfig = cfg.rag
    if not NumpyVectorStore.exists(rag_cfg.index_path):
        print(f"error: no index at {rag_cfg.index_path}; run "
              f"`python -m scanner rag-ingest` first", file=sys.stderr)
        return 1
    top_k = args.top_k or rag_cfg.top_k
    embedder = build_embedder(rag_cfg.embedder, rag_cfg.embedding_dim,
                              rag_cfg.st_model)
    store = load_store(rag_cfg.vector_store, rag_cfg.index_path)
    qv = embedder.embed([args.text])[0]
    results = store.search(qv, top_k=top_k)
    print(f"query: {args.text!r}  (top {top_k})\n")
    for i, rc in enumerate(results, 1):
        print(f"[{i}] score={rc.score:.3f}  {rc.citation()}")
        snippet = rc.chunk.text.strip().replace("\n", " ")
        print(f"    {snippet[:200]}{'...' if len(snippet) > 200 else ''}\n")
    return 0


def _cmd_ui(args) -> int:
    import subprocess

    app = Path(__file__).parent / "ui" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app),
           "--server.port", str(args.port), "--", "--config", args.config]
    print(f"launching review UI on http://localhost:{args.port} ...")
    try:
        return subprocess.call(cmd)
    except FileNotFoundError:
        print("error: streamlit not installed (pip install streamlit)",
              file=sys.stderr)
        return 1


def _cmd_train(args) -> int:
    cfg = _load_config(args.config)
    try:
        from ultralytics import YOLO
    except ImportError:
        print("error: ultralytics not installed (pip install ultralytics)",
              file=sys.stderr)
        return 1
    base = cfg.model.weights or "yolo11s.pt"
    print(f"fine-tuning {base} on {args.data} for {args.epochs} epochs "
          f"(imgsz={cfg.model.imgsz})")
    model = YOLO(base)
    model.train(data=args.data, epochs=args.epochs, imgsz=cfg.model.imgsz,
                device=None if cfg.model.device == "auto" else cfg.model.device)
    return 0
