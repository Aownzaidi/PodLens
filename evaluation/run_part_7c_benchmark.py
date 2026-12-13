"""Part 7C: performance benchmark & final Phase 4 audit.

PERFORMANCE BENCHMARK ONLY -- NOT a quality/accuracy evaluation. The synthetic
"on-topic" comments here are built by quoting fragments of the synthetic transcript
segments they are meant to match, so match rates and decision outcomes are
ARTIFICIALLY HIGH and carry no information about real-world alignment quality. Accuracy
numbers for this system live in Part 7B (see part_7b_consolidated_report.md); nothing in
this script's output should ever be read as a quality result.

What this measures: wall-clock per orchestration stage, peak memory, DB growth, and
comments/sec for the real Stage 5 orchestrator (AlignmentOrchestrationService.run) and
the real Stage 6 FastAPI surface (via fastapi.testclient.TestClient -- no network, no
YouTube calls), at 100 / 1,000 / 5,000 synthetic comments over a 300-segment synthetic
transcript, on disposable SQLite DBs only. The live podlens.db is never opened here.

Run modes:
  python -m evaluation.run_part_7c_benchmark --probe          # n=100 timing probe only
  python -m evaluation.run_part_7c_benchmark --full           # full matrix

Production defaults are used throughout (gate OFF, min_similarity 0.38); nothing in
app/ is modified. The embedding model is loaded ONCE and its load time is measured
separately so it is excluded from every per-size timing.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import sqlite3
import statistics
import tempfile
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.models.database_models import (
    Base,
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAnalysis,
    SentimentLabel,
    Transcript,
    TranscriptSegment,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
)
from app.services.alignment_orchestration_service import (
    AlignmentExecutionStage,
    AlignmentOrchestrationRequest,
    AlignmentOrchestrationService,
)
from app.services.embedding_service import get_shared_embedding_service

BASE = Path(__file__).parent
SEED = 7
SEGMENT_COUNT = 300
# Must be a syntactically valid 11-char YouTube ID: the Stage 6 API validates the
# format (the direct Stage 5 service calls do not). Does not collide with the 4 real
# evaluation videos.
VIDEO_ID = "bench7cVid1"

# Comment mix (fixed): on-topic / generic / explicit-timestamp
MIX_ON_TOPIC = 0.50
MIX_GENERIC = 0.30
MIX_TIMESTAMP = 0.20

# Set by --with-tracemalloc; see timed_orchestrator_run for why it defaults to False.
TRACEMALLOC_ENABLED = False


# ---------------------------------------------------------------------------
# Machine environment
# ---------------------------------------------------------------------------
class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _init_psapi():
    """Bind PSAPI with explicit signatures.

    ctypes defaults restype to c_int, which TRUNCATES the 64-bit HANDLE returned by
    GetCurrentProcess on Win64 and makes GetProcessMemoryInfo fail (returns 0). The
    argtypes/restype declarations below are required for this to work at all.
    """
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetCurrentProcess.argtypes = []
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    return k32, psapi


_K32, _PSAPI = _init_psapi()


def _current_working_set_bytes() -> int | None:
    """Current process RSS (working set) via PSAPI -- stdlib ctypes, no new packages."""
    try:
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = _K32.GetCurrentProcess()
        ok = _PSAPI.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), ctypes.sizeof(counters)
        )
        return int(counters.WorkingSetSize) if ok else None
    except Exception:
        return None


def _cpu_brand() -> str:
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor()


def machine_environment() -> dict:
    total_ram = None
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            total_ram = int(stat.ullTotalPhys)
    except Exception:
        pass

    torch_version = None
    torch_threads = None
    try:
        import torch

        torch_version = str(torch.__version__)
        torch_threads = int(torch.get_num_threads())
    except Exception:
        pass

    return {
        "cpu": _cpu_brand(),
        "cpu_logical_cores": os.cpu_count(),
        "total_ram_bytes": total_ram,
        "total_ram_gb": round(total_ram / (1024**3), 1) if total_ram else None,
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch_version,
        "torch_num_threads": torch_threads,
        "numpy": np.__version__,
    }


class PeakRSSSampler:
    """Polls process working set in a background thread to capture peak RSS per run.

    tracemalloc only sees the Python heap and therefore under-reports badly for a
    PyTorch workload (native/ATen allocations are invisible to it). psutil is NOT
    installed in this .venv and must not be installed without approval, so this uses
    the Windows PSAPI call directly via stdlib ctypes.
    """

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_bytes: int | None = None

    def __enter__(self) -> "PeakRSSSampler":
        start = _current_working_set_bytes()
        self.peak_bytes = start

        def _poll() -> None:
            while not self._stop.wait(self._interval):
                cur = _current_working_set_bytes()
                if cur is not None and (self.peak_bytes is None or cur > self.peak_bytes):
                    self.peak_bytes = cur

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        cur = _current_working_set_bytes()
        if cur is not None and (self.peak_bytes is None or cur > self.peak_bytes):
            self.peak_bytes = cur


# ---------------------------------------------------------------------------
# Synthetic content generation (fixed seed, deterministic)
# ---------------------------------------------------------------------------
_TOPIC_NOUNS = [
    "morning routine", "habit loop", "burnout recovery", "deep work", "sleep debt",
    "cold outreach", "pricing model", "churn rate", "product roadmap", "hiring bar",
    "remote culture", "founder guilt", "imposter syndrome", "creative block", "audience trust",
    "editing workflow", "sponsor deal", "newsletter growth", "retention curve", "content calendar",
    "mental model", "decision fatigue", "risk appetite", "second brain", "weekly review",
    "strength training", "nutrition plan", "recovery day", "breathing practice", "meditation habit",
]
_VERBS = [
    "completely reshaped", "quietly undermined", "accelerated", "forced a rethink of",
    "clarified", "exposed the limits of", "normalized", "complicated", "validated", "reframed",
]
_OBJECTS = [
    "the way the team plans a quarter", "how I think about saying no",
    "the first ninety minutes of my day", "what I measure every single week",
    "the stories I tell myself about failure", "the budget conversation with my co-founder",
    "how we onboard a new listener", "the boundary between work and rest",
    "the metrics nobody wants to look at", "the advice I give younger creators",
]
_CONNECTORS = [
    "And honestly,", "What surprised me was that", "The uncomfortable part is that",
    "Looking back,", "The data suggested that", "For a long time I assumed", "In practice,",
]
_GENERIC_COMMENTS = [
    "great episode!", "love this", "thanks!", "amazing 🙌", "first", "so good",
    "this was fire", "needed this today", "subscribed", "👏👏👏", "best podcast",
    "wow", "incredible stuff", "yes!!", "more of this please",
]


def _make_segment_texts(rng: np.random.Generator, count: int) -> list[str]:
    """Realistic-length transcript segments (~300-600 chars) with distinguishable topics."""
    texts: list[str] = []
    for idx in range(count):
        topic = _TOPIC_NOUNS[idx % len(_TOPIC_NOUNS)]
        secondary = _TOPIC_NOUNS[(idx * 7 + 3) % len(_TOPIC_NOUNS)]
        target_len = int(rng.integers(300, 601))
        parts: list[str] = []
        total = 0
        while total < target_len:
            connector = _CONNECTORS[int(rng.integers(0, len(_CONNECTORS)))]
            verb = _VERBS[int(rng.integers(0, len(_VERBS)))]
            obj = _OBJECTS[int(rng.integers(0, len(_OBJECTS)))]
            noun = topic if rng.random() < 0.7 else secondary
            sentence = f"{connector} the {noun} {verb} {obj}."
            parts.append(sentence)
            total += len(sentence) + 1
        texts.append(" ".join(parts))
    return texts


def _make_comment_texts(
    rng: np.random.Generator, count: int, segment_texts: list[str], segment_spans: list[tuple[float, float]]
) -> list[str]:
    """Fixed mix: 50% on-topic (quotes segment text -> artificially easy), 30% generic, 20% timestamped."""
    n_on_topic = int(count * MIX_ON_TOPIC)
    n_generic = int(count * MIX_GENERIC)
    n_timestamp = count - n_on_topic - n_generic

    texts: list[str] = []

    for _ in range(n_on_topic):
        seg_idx = int(rng.integers(0, len(segment_texts)))
        words = segment_texts[seg_idx].split()
        start = int(rng.integers(0, max(1, len(words) - 16)))
        quote = " ".join(words[start : start + 16])
        lead = _CONNECTORS[int(rng.integers(0, len(_CONNECTORS)))]
        texts.append(f"{lead} this bit really landed for me: {quote} I keep coming back to it.")

    for _ in range(n_generic):
        texts.append(_GENERIC_COMMENTS[int(rng.integers(0, len(_GENERIC_COMMENTS)))])

    for _ in range(n_timestamp):
        seg_idx = int(rng.integers(0, len(segment_texts)))
        mid = (segment_spans[seg_idx][0] + segment_spans[seg_idx][1]) / 2.0
        mm, ss = int(mid // 60), int(mid % 60)
        words = segment_texts[seg_idx].split()
        start = int(rng.integers(0, max(1, len(words) - 8)))
        quote = " ".join(words[start : start + 8])
        texts.append(f"{mm}:{ss:02d} exactly this — {quote}")

    perm = rng.permutation(len(texts))
    return [texts[i] for i in perm]


# ---------------------------------------------------------------------------
# Disposable DB (schema only, no live data ever copied)
# ---------------------------------------------------------------------------
def make_disposable_db(db_path: Path):
    if db_path.exists():
        db_path.unlink()
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 15.0},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    Base.metadata.create_all(engine)
    SessionFactory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return engine, SessionFactory


def seed_synthetic_video(SessionFactory, *, n_comments: int, seed: int = SEED) -> tuple[int, int, list[str], list[tuple[float, float]]]:
    """Seed one synthetic video: 300 segments + n_comments comments (all non-spam)."""
    rng = np.random.default_rng(seed)
    now = datetime.now(timezone.utc)

    segment_texts = _make_segment_texts(rng, SEGMENT_COUNT)
    spans: list[tuple[float, float]] = []
    cursor = 0.0
    for _ in range(SEGMENT_COUNT):
        dur = float(rng.integers(15, 31))
        spans.append((cursor, cursor + dur))
        cursor += dur

    comment_texts = _make_comment_texts(rng, n_comments, segment_texts, spans)

    with SessionFactory() as db:
        v = Video(
            video_id=VIDEO_ID,
            url=f"https://www.youtube.com/watch?v={VIDEO_ID}",
            title="Synthetic Benchmark Episode",
            channel_title="Synthetic Benchmark Channel",
            collected_at=now,
        )
        db.add(v)
        db.flush()

        tx = Transcript(
            video_id=v.id,
            version_number=1,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            status=TranscriptStatus.AVAILABLE,
            timestamp_available=True,
            language="en",
            raw_content=" ".join(segment_texts[:5]),
            created_at=now,
        )
        db.add(tx)
        db.flush()

        db.add_all(
            [
                TranscriptSegment(
                    transcript_id=tx.id,
                    segment_index=i,
                    start_seconds=spans[i][0],
                    end_seconds=spans[i][1],
                    text=segment_texts[i],
                )
                for i in range(SEGMENT_COUNT)
            ]
        )
        db.flush()

        for i, txt in enumerate(comment_texts):
            c = Comment(
                video_id=v.id,
                youtube_comment_id=f"{VIDEO_ID}_c_{i}",
                author_display_name=f"User {i}",
                original_text=txt,
                processed_text=txt,
                like_count=int(i % 17),
                collected_at=now,
            )
            db.add(c)
            db.flush()
            db.add(
                CommentAnalysis(
                    comment_id=c.id,
                    is_spam=False,
                    spam_confidence=0.03,
                    sentiment_label=SentimentLabel.POSITIVE,
                )
            )
        db.commit()
        return int(v.id), int(tx.id), segment_texts, spans


def add_incremental_comments(SessionFactory, *, video_pk: int, existing: int, n_new: int, segment_texts, spans, seed: int) -> None:
    """Append ~10% new synthetic comments to the same video (for the incremental-cache run)."""
    rng = np.random.default_rng(seed)
    now = datetime.now(timezone.utc)
    texts = _make_comment_texts(rng, n_new, segment_texts, spans)
    with SessionFactory() as db:
        for i, txt in enumerate(texts):
            c = Comment(
                video_id=video_pk,
                youtube_comment_id=f"{VIDEO_ID}_inc_{existing + i}",
                author_display_name=f"IncUser {i}",
                original_text=txt,
                processed_text=txt,
                like_count=1,
                collected_at=now,
            )
            db.add(c)
            db.flush()
            db.add(
                CommentAnalysis(
                    comment_id=c.id, is_spam=False, spam_confidence=0.03, sentiment_label=SentimentLabel.POSITIVE
                )
            )
        db.commit()


# ---------------------------------------------------------------------------
# Embedding split instrumentation
# ---------------------------------------------------------------------------
@contextmanager
def instrument_embedding_calls():
    """Split transcript-segment embedding from comment embedding, without touching app/.

    The orchestrator imports both functions into its own module namespace
    (app/services/alignment_orchestration_service.py lines 75-76) and calls them as bare
    names, so rebinding those module attributes at runtime intercepts them. This is
    benchmark-side instrumentation only -- the same monkeypatch technique the existing
    test suite uses -- and the originals are restored in `finally`. No file under app/
    is modified.

    Transcript-segment embedding is a FIXED per-transcript cost (300 segments here),
    independent of comment count, and is cached in transcript_segment_embeddings, so it
    is paid on a fresh DB and reused afterwards. Separating it lets comments/sec be
    computed on the per-comment work as well as end-to-end.
    """
    import app.services.alignment_orchestration_service as orch_mod

    stats = {
        "transcript_segment_embedding_seconds": 0.0,
        "comment_embedding_seconds": 0.0,
        "transcript_embedding_calls": 0,
        "comment_embedding_calls": 0,
        "comments_encoded": 0,
    }
    orig_tx = orch_mod.prepare_transcript_embeddings_for_alignment
    orig_c = orch_mod.prepare_comment_embeddings

    def _wrapped_tx(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_tx(*args, **kwargs)
        finally:
            stats["transcript_segment_embedding_seconds"] += time.perf_counter() - t0
            stats["transcript_embedding_calls"] += 1

    def _wrapped_c(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            res = orig_c(*args, **kwargs)
        finally:
            stats["comment_embedding_seconds"] += time.perf_counter() - t0
            stats["comment_embedding_calls"] += 1
        stats["comments_encoded"] += int(getattr(res, "encoded_count", 0) or 0)
        return res

    orch_mod.prepare_transcript_embeddings_for_alignment = _wrapped_tx
    orch_mod.prepare_comment_embeddings = _wrapped_c
    try:
        yield stats
    finally:
        orch_mod.prepare_transcript_embeddings_for_alignment = orig_tx
        orch_mod.prepare_comment_embeddings = orig_c


# ---------------------------------------------------------------------------
# One timed orchestrator run
# ---------------------------------------------------------------------------
def timed_orchestrator_run(
    orch: AlignmentOrchestrationService,
    *,
    video_id: str,
    transcript_id: int,
    db_path: Path,
    label: str,
) -> dict:
    stage_marks: list[tuple[str, float]] = []

    def _cb(stage: AlignmentExecutionStage, _tx_id: int | None) -> None:
        stage_marks.append((stage.value if hasattr(stage, "value") else str(stage), time.perf_counter()))

    size_before = _db_total_bytes(db_path)

    # tracemalloc traces every allocation and measurably inflates wall-clock on this
    # allocation-heavy workload, so it is OFF by default: the headline timings must not
    # include profiler overhead. Peak RSS (PSAPI) is the better memory metric anyway
    # because it includes native/PyTorch allocations. Enable with --with-tracemalloc for
    # a separate, clearly-labelled Python-heap measurement pass.
    if TRACEMALLOC_ENABLED:
        tracemalloc.start()
    with PeakRSSSampler() as rss, instrument_embedding_calls() as emb_stats:
        t0 = time.perf_counter()
        result = orch.run(
            AlignmentOrchestrationRequest(
                video_id=video_id,
                transcript_id=transcript_id,
                include_topics=True,
            ),
            stage_callback=_cb,
        )
        total = time.perf_counter() - t0
    if TRACEMALLOC_ENABLED:
        _py_current, py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    else:
        py_peak = 0

    stage_durations: dict[str, float] = {}
    for i in range(len(stage_marks) - 1):
        name = stage_marks[i][0]
        stage_durations[name] = round(stage_marks[i + 1][1] - stage_marks[i][1], 4)
    if stage_marks:
        stage_durations[f"{stage_marks[-1][0]}_to_return"] = round(t0 + total - stage_marks[-1][1], 4)

    size_after = _db_total_bytes(db_path)

    return {
        "label": label,
        "total_seconds": round(total, 4),
        "stage_durations_seconds": stage_durations,
        "embedding_split_seconds": {
            "transcript_segments_fixed_cost": round(emb_stats["transcript_segment_embedding_seconds"], 4),
            "comments": round(emb_stats["comment_embedding_seconds"], 4),
            "transcript_embedding_calls": emb_stats["transcript_embedding_calls"],
            "comment_embedding_calls": emb_stats["comment_embedding_calls"],
            "comments_encoded": emb_stats["comments_encoded"],
        },
        "stage_order": [m[0] for m in stage_marks],
        "lifecycle_status": result.lifecycle_status.value if hasattr(result.lifecycle_status, "value") else str(result.lifecycle_status),
        "execution_stage": result.execution_stage.value if hasattr(result.execution_stage, "value") else str(result.execution_stage),
        "cache_reused": bool(result.cache_reused),
        "reused_comment_count": int(result.reused_comment_count),
        "newly_processed_comment_count": int(result.newly_processed_comment_count),
        "run_id": result.run_id,
        "db_size_bytes_before": size_before,
        "db_size_bytes_after": size_after,
        "peak_rss_bytes": rss.peak_bytes,
        "peak_rss_mb": round(rss.peak_bytes / (1024**2), 1) if rss.peak_bytes else None,
        "python_heap_peak_bytes": int(py_peak) if TRACEMALLOC_ENABLED else None,
        "python_heap_peak_mb": round(py_peak / (1024**2), 1) if TRACEMALLOC_ENABLED else None,
        "tracemalloc_enabled": TRACEMALLOC_ENABLED,
    }


def decision_count(SessionFactory, run_id: int | None) -> int:
    if run_id is None:
        return 0
    with SessionFactory() as db:
        return int(
            db.scalar(
                select(func.count()).select_from(CommentAlignmentDecision).where(
                    CommentAlignmentDecision.alignment_run_id == run_id
                )
            )
            or 0
        )


def reference_subset_fingerprint(SessionFactory, run_id: int | None, limit: int = 10) -> list[tuple]:
    """Stable fingerprint of the first `limit` decisions, for cold-vs-warm identity checks."""
    if run_id is None:
        return []
    with SessionFactory() as db:
        rows = db.execute(
            select(
                CommentAlignmentDecision.comment_id,
                CommentAlignmentDecision.outcome_status,
                CommentAlignmentDecision.is_matched,
            )
            .where(CommentAlignmentDecision.alignment_run_id == run_id)
            .order_by(CommentAlignmentDecision.comment_id)
            .limit(limit)
        ).all()
    return [(int(r[0]), str(r[1]), bool(r[2])) for r in rows]


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------
def run_probe(reps: int = 3, n_comments: int = 100) -> dict:
    settings = get_settings()

    print("Loading embedding model once (timed separately, excluded from per-size timings)...")
    emb = get_shared_embedding_service(
        model_name=settings.embedding_model_name,
        model_revision=settings.embedding_model_revision,
        expected_dim=settings.embedding_dimensions,
        max_seq_length=settings.embedding_max_seq_length,
        batch_size=settings.embedding_batch_size,
        force_cpu=settings.force_cpu,
        local_files_only=settings.embedding_local_files_only,
    )
    t0 = time.perf_counter()
    emb.load()
    model_load_seconds = round(time.perf_counter() - t0, 3)
    print(f"  model load: {model_load_seconds}s (ready={emb.is_ready()})")

    reps_out: list[dict] = []
    for rep in range(reps):
        db_path = BASE / f"_part7c_probe_rep{rep}.db"
        engine, SessionFactory = make_disposable_db(db_path)
        try:
            video_pk, tx_id, segment_texts, spans = seed_synthetic_video(
                SessionFactory, n_comments=n_comments, seed=SEED + rep
            )
            orch = AlignmentOrchestrationService.from_settings(
                settings, session_factory=SessionFactory, embedding_service=emb
            )

            cold = timed_orchestrator_run(
                orch, video_id=VIDEO_ID, transcript_id=tx_id, db_path=db_path, label="cold"
            )
            cold["decision_rows"] = decision_count(SessionFactory, cold["run_id"])
            cold_fp = reference_subset_fingerprint(SessionFactory, cold["run_id"])

            warm = timed_orchestrator_run(
                orch, video_id=VIDEO_ID, transcript_id=tx_id, db_path=db_path, label="warm_exact_repeat"
            )
            warm_fp = reference_subset_fingerprint(SessionFactory, warm["run_id"] or cold["run_id"])

            n_new = max(1, int(round(n_comments * 0.10)))
            add_incremental_comments(
                SessionFactory,
                video_pk=video_pk,
                existing=n_comments,
                n_new=n_new,
                segment_texts=segment_texts,
                spans=spans,
                seed=SEED + 1000 + rep,
            )
            incr = timed_orchestrator_run(
                orch, video_id=VIDEO_ID, transcript_id=tx_id, db_path=db_path, label="incremental_plus_10pct"
            )
            incr["decision_rows"] = decision_count(SessionFactory, incr["run_id"])
            incr["added_comments"] = n_new

            reps_out.append(
                {
                    "rep": rep,
                    "cold": cold,
                    "warm_exact_repeat": warm,
                    "incremental_plus_10pct": incr,
                    "checks": {
                        "cold_status_completed": cold["lifecycle_status"] == "completed",
                        "cold_decision_rows_equal_comments": cold["decision_rows"] == n_comments,
                        "warm_cache_reused_flag": warm["cache_reused"],
                        "reference_subset_identical_cold_vs_warm": cold_fp == warm_fp,
                        "incremental_decision_rows_equal_total": incr["decision_rows"] == n_comments + n_new,
                    },
                }
            )
        finally:
            engine.dispose()
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(db_path) + suffix)
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    cold_times = [r["cold"]["total_seconds"] for r in reps_out]
    warm_times = [r["warm_exact_repeat"]["total_seconds"] for r in reps_out]
    incr_times = [r["incremental_plus_10pct"]["total_seconds"] for r in reps_out]

    median_cold = statistics.median(cold_times)
    return {
        "mode": "probe",
        "n_comments": n_comments,
        "reps": reps,
        "machine": machine_environment(),
        "model_load_seconds_excluded_from_timings": model_load_seconds,
        "median_cold_seconds": round(median_cold, 3),
        "median_warm_seconds": round(statistics.median(warm_times), 3),
        "median_incremental_seconds": round(statistics.median(incr_times), 3),
        "cold_seconds_all_reps": cold_times,
        "comments_per_second_cold": round(n_comments / median_cold, 1) if median_cold else None,
        "linear_estimate_1000_seconds": round(median_cold * (1000 / n_comments), 1),
        "linear_estimate_5000_seconds": round(median_cold * (5000 / n_comments), 1),
        "reps_detail": reps_out,
        "quality_disclaimer": (
            "PERFORMANCE ONLY. Synthetic on-topic comments quote the segment text they "
            "target, so match rates here are artificially high and are NOT quality results."
        ),
    }


# ---------------------------------------------------------------------------
# Shared setup helpers
# ---------------------------------------------------------------------------
# Partials live OUTSIDE the repo so no temporary artifacts are ever committed.
PARTIAL_DIR = Path(tempfile.gettempdir()) / "podlens_part7c"


def load_shared_embedding(settings) -> tuple[object, float]:
    emb = get_shared_embedding_service(
        model_name=settings.embedding_model_name,
        model_revision=settings.embedding_model_revision,
        expected_dim=settings.embedding_dimensions,
        max_seq_length=settings.embedding_max_seq_length,
        batch_size=settings.embedding_batch_size,
        force_cpu=settings.force_cpu,
        local_files_only=settings.embedding_local_files_only,
    )
    t0 = time.perf_counter()
    emb.load()
    return emb, round(time.perf_counter() - t0, 3)


def build_orchestrator(settings, SessionFactory, emb, *, gate_on: bool = False):
    """Production-default orchestrator, or an explicit gate-ON variant (optional rows)."""
    if not gate_on:
        return AlignmentOrchestrationService.from_settings(
            settings, session_factory=SessionFactory, embedding_service=emb
        )
    # Gate ON is a CONFIG-level flag, so enable it the legitimate way: a local Settings
    # object with the gate on (production app/config.py defaults are NOT modified).
    gate_settings = settings.model_copy(
        update={
            "alignment_relevance_gate_enabled": True,
            "alignment_algorithm_version": "align-v1.1",
        }
    )
    return AlignmentOrchestrationService.from_settings(
        gate_settings, session_factory=SessionFactory, embedding_service=emb
    )


def _db_total_bytes(db_path: Path) -> int:
    """Total on-disk footprint: main DB + WAL + SHM.

    journal_mode=WAL means committed data can still live in the -wal sidecar until a
    checkpoint, so measuring only the .db file reports a misleading ~4 KB for smaller
    runs. All three files together are the honest number.
    """
    total = 0
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            total += p.stat().st_size
    return total


def _cleanup_db(engine, db_path: Path) -> None:
    engine.dispose()
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Orchestrator leg, one size
# ---------------------------------------------------------------------------
def run_size(n_comments: int, reps: int, *, gate_on: bool = False) -> dict:
    settings = get_settings()
    emb, model_load_seconds = load_shared_embedding(settings)
    tag = "gate_on" if gate_on else "gate_off"
    print(f"n={n_comments} reps={reps} ({tag}); model load {model_load_seconds}s (excluded)")

    reps_out: list[dict] = []
    for rep in range(reps):
        db_path = BASE / f"_part7c_{tag}_{n_comments}_rep{rep}.db"
        engine, SessionFactory = make_disposable_db(db_path)
        try:
            t_seed = time.perf_counter()
            video_pk, tx_id, segment_texts, spans = seed_synthetic_video(
                SessionFactory, n_comments=n_comments, seed=SEED + rep
            )
            seed_seconds = round(time.perf_counter() - t_seed, 2)
            orch = build_orchestrator(settings, SessionFactory, emb, gate_on=gate_on)

            try:
                cold = timed_orchestrator_run(
                    orch, video_id=VIDEO_ID, transcript_id=tx_id, db_path=db_path, label="cold"
                )
            except Exception as exc:
                if not gate_on:
                    raise  # the shipped-default path must never fail silently
                # Gate-ON is the OPTIONAL row; record the failure as a finding and stop
                # this variant rather than crashing the whole benchmark.
                failure = {
                    "n_comments": n_comments,
                    "gate": tag,
                    "status": "FAILED",
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "finding": (
                        "With alignment_relevance_gate_enabled=True the Stage 5 orchestrator "
                        "cannot persist a run at all. Stage 2 computes each comment's content "
                        "hash WITH relevance_gate_enabled=True "
                        "(app/services/comment_alignment_service.py compute_comment_content_hash), "
                        "but the persistence revalidation at "
                        "app/database/alignment_repository.py:1836-1844 recomputes that hash "
                        "WITHOUT passing relevance_gate_enabled, so it always uses the "
                        "parameter default (False). The two hashes can therefore never match "
                        "when the gate is on, and persistence raises StaleAlignmentSnapshotError "
                        "on the first comment. Reproduced identically whether the gate is "
                        "enabled via an injected matching_config or via a gate-ON Settings "
                        "object, so it is not an artifact of how the flag is supplied. NOT "
                        "FIXED HERE (Part 7C makes no production code changes) -- reported for "
                        "a separate, approved fix."
                    ),
                }
                PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
                (PARTIAL_DIR / f"size_{n_comments}_{tag}.json").write_text(
                    json.dumps(failure, indent=2, default=str), encoding="utf-8"
                )
                print(f"  GATE-ON FAILED: {type(exc).__name__}: {exc}")
                print("  -> recorded as a defect finding; see report.")
                return failure
            cold["decision_rows"] = decision_count(SessionFactory, cold["run_id"])
            cold["seed_seconds_excluded"] = seed_seconds
            cold_fp = reference_subset_fingerprint(SessionFactory, cold["run_id"])
            print(f"  rep{rep} cold {cold['total_seconds']}s "
                  f"(tx-emb {cold['embedding_split_seconds']['transcript_segments_fixed_cost']}s, "
                  f"cmt-emb {cold['embedding_split_seconds']['comments']}s)")

            warm = timed_orchestrator_run(
                orch, video_id=VIDEO_ID, transcript_id=tx_id, db_path=db_path, label="warm_exact_repeat"
            )
            warm_fp = reference_subset_fingerprint(SessionFactory, warm["run_id"] or cold["run_id"])
            print(f"  rep{rep} warm {warm['total_seconds']}s cache_reused={warm['cache_reused']}")

            n_new = max(1, int(round(n_comments * 0.10)))
            add_incremental_comments(
                SessionFactory,
                video_pk=video_pk,
                existing=n_comments,
                n_new=n_new,
                segment_texts=segment_texts,
                spans=spans,
                seed=SEED + 1000 + rep,
            )
            incr = timed_orchestrator_run(
                orch, video_id=VIDEO_ID, transcript_id=tx_id, db_path=db_path, label="incremental_plus_10pct"
            )
            incr["decision_rows"] = decision_count(SessionFactory, incr["run_id"])
            incr["added_comments"] = n_new
            print(f"  rep{rep} incremental +{n_new}: {incr['total_seconds']}s "
                  f"reused={incr['reused_comment_count']} new={incr['newly_processed_comment_count']}")

            reps_out.append(
                {
                    "rep": rep,
                    "cold": cold,
                    "warm_exact_repeat": warm,
                    "incremental_plus_10pct": incr,
                    "checks": {
                        "cold_status_completed": cold["lifecycle_status"] == "completed",
                        "cold_decision_rows_equal_comments": cold["decision_rows"] == n_comments,
                        "warm_cache_reused_flag": warm["cache_reused"],
                        "reference_subset_identical_cold_vs_warm": cold_fp == warm_fp,
                        "incremental_decision_rows_equal_total": incr["decision_rows"] == n_comments + n_new,
                        "incremental_reused_equals_original": incr["reused_comment_count"] == n_comments,
                        "incremental_new_equals_added": incr["newly_processed_comment_count"] == n_new,
                    },
                }
            )
        finally:
            _cleanup_db(engine, db_path)

    def _median(key: str, field: str = "total_seconds") -> float:
        return round(statistics.median([r[key][field] for r in reps_out]), 3)

    cold_median = _median("cold")
    cmt_emb_median = round(
        statistics.median([r["cold"]["embedding_split_seconds"]["comments"] for r in reps_out]), 3
    )
    tx_emb_median = round(
        statistics.median(
            [r["cold"]["embedding_split_seconds"]["transcript_segments_fixed_cost"] for r in reps_out]
        ),
        3,
    )
    out = {
        "n_comments": n_comments,
        "gate": tag,
        "reps": reps,
        "model_load_seconds_excluded": model_load_seconds,
        "median_cold_seconds": cold_median,
        "median_warm_seconds": _median("warm_exact_repeat"),
        "median_incremental_seconds": _median("incremental_plus_10pct"),
        "median_transcript_segment_embedding_seconds_fixed": tx_emb_median,
        "median_comment_embedding_seconds": cmt_emb_median,
        "comments_per_second_end_to_end": round(n_comments / cold_median, 1) if cold_median else None,
        "comments_per_second_comment_embedding_only": (
            round(n_comments / cmt_emb_median, 1) if cmt_emb_median else None
        ),
        "comments_per_second_excluding_fixed_transcript_cost": (
            round(n_comments / (cold_median - tx_emb_median), 1)
            if cold_median - tx_emb_median > 0
            else None
        ),
        "median_peak_rss_mb": round(
            statistics.median([r["cold"]["peak_rss_mb"] or 0 for r in reps_out]), 1
        ),
        "median_python_heap_peak_mb": (
            round(statistics.median([r["cold"]["python_heap_peak_mb"] for r in reps_out]), 1)
            if TRACEMALLOC_ENABLED
            else None
        ),
        "tracemalloc_enabled": TRACEMALLOC_ENABLED,
        "median_db_size_bytes_after_cold": int(
            statistics.median([r["cold"]["db_size_bytes_after"] for r in reps_out])
        ),
        "all_checks_passed": all(all(r["checks"].values()) for r in reps_out),
        "reps_detail": reps_out,
    }
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_tracemalloc" if TRACEMALLOC_ENABLED else ""
    (PARTIAL_DIR / f"size_{n_comments}_{tag}{suffix}.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8"
    )
    print(f"  -> wrote partial for n={n_comments} ({tag}); all checks passed: {out['all_checks_passed']}")
    return out


# ---------------------------------------------------------------------------
# Stage 6 API leg (FastAPI TestClient; no network, disposable DB only)
# ---------------------------------------------------------------------------
@contextmanager
def api_client_for(SessionFactory, settings):
    """TestClient wired to the disposable DB.

    Safety: app.main.init_db is stubbed so the TestClient lifespan never touches the
    live podlens.db, and get_db is overridden so the background job's session factory is
    derived (via _session_factory_for_db) from the disposable engine's bind rather than
    falling back to SessionLocal.
    """
    from fastapi.testclient import TestClient

    import app.main as app_main
    from app.api import comment_alignment as ca_api
    from app.database.connection import get_db
    from app.main import app

    def _override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    orig_init_db = app_main.init_db
    app_main.init_db = lambda: None
    app.dependency_overrides[get_db] = _override_get_db
    ca_api._ALIGNMENT_JOB_MANAGER.startup(settings)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        app_main.init_db = orig_init_db


def _poll_until_terminal(client, video_id: str, job_id: str, timeout: float) -> dict:
    terminal = {"completed", "cached_reused", "partial", "unavailable", "failed", "cancelled"}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(
            f"/api/videos/{video_id}/comment-alignment/status", params={"job_id": job_id}
        )
        if resp.status_code == 200 and resp.json().get("lifecycle_status") in terminal:
            return resp.json()
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} not terminal within {timeout}s")


def run_api_leg(n_comments: int, timeout: float) -> dict:
    settings = get_settings()
    emb, _ = load_shared_embedding(settings)
    db_path = BASE / f"_part7c_api_{n_comments}.db"
    engine, SessionFactory = make_disposable_db(db_path)
    try:
        _, tx_id, _, _ = seed_synthetic_video(SessionFactory, n_comments=n_comments, seed=SEED)
        with api_client_for(SessionFactory, settings) as client:
            with PeakRSSSampler() as rss:
                t0 = time.perf_counter()
                resp = client.post(
                    f"/api/videos/{VIDEO_ID}/comment-alignment/process",
                    json={"transcript_id": tx_id},
                )
                assert resp.status_code == 202, resp.text
                job_id = resp.json()["job_id"]
                final = _poll_until_terminal(client, VIDEO_ID, job_id, timeout)
                total = time.perf_counter() - t0

            status = client.get(
                f"/api/videos/{VIDEO_ID}/comment-alignment/status", params={"transcript_id": tx_id}
            )
            run_id = None
            with SessionFactory() as db:
                run_id = db.scalar(
                    select(CommentAlignmentRun.id)
                    .where(CommentAlignmentRun.transcript_id == tx_id)
                    .order_by(CommentAlignmentRun.id.desc())
                )
            rows = decision_count(SessionFactory, run_id)

        out = {
            "n_comments": n_comments,
            "total_seconds_post_to_terminal": round(total, 3),
            "lifecycle_status": final.get("lifecycle_status"),
            "http_post_status": 202,
            "status_endpoint_http": status.status_code,
            "decision_rows": rows,
            "decision_rows_equal_comments": rows == n_comments,
            "peak_rss_mb": round(rss.peak_bytes / (1024**2), 1) if rss.peak_bytes else None,
            "db_size_bytes_total_including_wal": _db_total_bytes(db_path),
            "comments_per_second_end_to_end": round(n_comments / total, 1) if total else None,
        }
        print(f"API leg n={n_comments}: {out['total_seconds_post_to_terminal']}s "
              f"status={out['lifecycle_status']} rows={rows}/{n_comments}")
        PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
        (PARTIAL_DIR / f"api_{n_comments}.json").write_text(
            json.dumps(out, indent=2, default=str), encoding="utf-8"
        )
        return out
    finally:
        _cleanup_db(engine, db_path)


# ---------------------------------------------------------------------------
# Concurrency / cancel confirmation (existing guards, unchanged)
# ---------------------------------------------------------------------------
def run_concurrency_checks(n_comments: int = 1000) -> dict:
    settings = get_settings()
    emb, _ = load_shared_embedding(settings)
    results: dict = {"n_comments": n_comments}

    # (a) two concurrent identical POSTs for the same video
    db_path = BASE / f"_part7c_conc_{n_comments}.db"
    engine, SessionFactory = make_disposable_db(db_path)
    try:
        _, tx_id, _, _ = seed_synthetic_video(SessionFactory, n_comments=n_comments, seed=SEED)
        with api_client_for(SessionFactory, settings) as client:
            def _post():
                return client.post(
                    f"/api/videos/{VIDEO_ID}/comment-alignment/process",
                    json={"transcript_id": tx_id},
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1, f2 = pool.submit(_post), pool.submit(_post)
                r1, r2 = f1.result(), f2.result()
            codes = sorted([r1.status_code, r2.status_code])
            job_ids = [
                r.json().get("job_id") for r in (r1, r2) if r.status_code == 202
            ]
            coalesced_flags = [r.json().get("coalesced") for r in (r1, r2) if r.status_code == 202]
            results["concurrent_posts"] = {
                "http_codes": codes,
                "job_ids": job_ids,
                "distinct_job_ids": len(set(job_ids)),
                "coalesced_flags": coalesced_flags,
                "coalesced_to_single_job": len(set(job_ids)) == 1 and len(job_ids) == 2,
            }
            if job_ids:
                final = _poll_until_terminal(client, VIDEO_ID, job_ids[0], timeout=300.0)
                results["concurrent_posts"]["final_status"] = final.get("lifecycle_status")
            print(f"  concurrent POSTs: codes={codes} distinct_jobs={len(set(job_ids))} "
                  f"coalesced={coalesced_flags}")
    finally:
        _cleanup_db(engine, db_path)

    # (b) cancel mid-run
    db_path2 = BASE / f"_part7c_cancel_{n_comments}.db"
    engine2, SessionFactory2 = make_disposable_db(db_path2)
    try:
        _, tx_id2, _, _ = seed_synthetic_video(SessionFactory2, n_comments=n_comments, seed=SEED)
        with api_client_for(SessionFactory2, settings) as client:
            resp = client.post(
                f"/api/videos/{VIDEO_ID}/comment-alignment/process", json={"transcript_id": tx_id2}
            )
            job_id = resp.json()["job_id"]
            time.sleep(2.0)  # let it get into the embedding stage
            cancel = client.post(
                f"/api/videos/{VIDEO_ID}/comment-alignment/cancel", json={"job_id": job_id}
            )
            final = _poll_until_terminal(client, VIDEO_ID, job_id, timeout=300.0)
            results["cancel_mid_run"] = {
                "cancel_http": cancel.status_code,
                "final_status": final.get("lifecycle_status"),
                "cancel_accepted": cancel.status_code in (200, 202),
                "reached_terminal_state": True,
            }
            print(f"  cancel mid-run: http={cancel.status_code} final={final.get('lifecycle_status')}")
    finally:
        _cleanup_db(engine2, db_path2)

    results["note"] = (
        "Confirmation pass against the existing, already-tested guards "
        "(_InProcessAlignmentGuard + CommentAlignmentJobManager). No guard behaviour was "
        "modified by this benchmark."
    )
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    (PARTIAL_DIR / "concurrency.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    return results


# ---------------------------------------------------------------------------
# Live DB integrity audit (READ-ONLY)
# ---------------------------------------------------------------------------
EXPECTED_LIVE_DB_SHA256 = "e740e16552ecf896f8ae7ba4686f4c605f1d01cc08848a612bcfa2e358add376"


def live_db_integrity_check() -> dict:
    live = BASE.parent / "podlens.db"
    if not live.exists():
        return {"error": "podlens.db not found", "path": str(live)}

    sha = hashlib.sha256()
    with live.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            sha.update(chunk)
    digest = sha.hexdigest()

    # Read-only URI connection: never opens a write transaction against the live DB.
    uri = f"file:{live.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        conn.close()

    out = {
        "path": str(live),
        "size_bytes": live.stat().st_size,
        "sha256": digest,
        "sha256_expected_from_handover": EXPECTED_LIVE_DB_SHA256,
        "sha256_matches_handover": digest == EXPECTED_LIVE_DB_SHA256,
        "integrity_check": integrity,
        "integrity_ok": integrity == ["ok"],
        "foreign_key_violations": len(fk_rows),
        "foreign_key_check_ok": len(fk_rows) == 0,
        "opened_read_only": True,
    }
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    (PARTIAL_DIR / "integrity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "integrity_check"}, indent=2))
    return out


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------
def assemble_report() -> None:
    if not PARTIAL_DIR.exists():
        raise SystemExit(f"No partials found in {PARTIAL_DIR}")
    partials = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in PARTIAL_DIR.glob("*.json")}
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "machine": machine_environment(),
        "design": {
            "transcript_segments": SEGMENT_COUNT,
            "comment_sizes": [100, 1000, 5000],
            "comment_mix": {
                "on_topic": MIX_ON_TOPIC,
                "generic": MIX_GENERIC,
                "explicit_timestamp": MIX_TIMESTAMP,
            },
            "seed": SEED,
            "gate": "OFF (shipped production default) for the primary matrix; one optional gate-ON row at n=1000",
            "db": "disposable SQLite per run, schema via Base.metadata.create_all; live podlens.db never opened for writing",
        },
        "quality_disclaimer": (
            "PERFORMANCE BENCHMARK ONLY. Synthetic on-topic comments are built by quoting "
            "fragments of the segment they target, so match rates and decision outcomes here "
            "are ARTIFICIALLY HIGH and are NOT quality results. Alignment quality is measured "
            "in Part 7B (part_7b_consolidated_report.md)."
        ),
        "partials": partials,
    }
    out_path = BASE / "part_7c_benchmark_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out_path} ({len(partials)} partials: {sorted(partials)})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="n=100 timing probe only")
    parser.add_argument("--size", type=int, help="run the orchestrator leg for one size")
    parser.add_argument("--api-leg", type=int, help="run the Stage 6 API leg for one size")
    parser.add_argument("--concurrency", action="store_true", help="concurrency/cancel confirmation")
    parser.add_argument("--integrity", action="store_true", help="read-only live podlens.db audit")
    parser.add_argument("--assemble", action="store_true", help="merge partials into the report")
    parser.add_argument("--gate-on", action="store_true", help="optional gate-ON variant")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument(
        "--with-tracemalloc",
        action="store_true",
        help="enable tracemalloc (inflates wall-clock; use only for a Python-heap pass)",
    )
    args = parser.parse_args()

    if args.with_tracemalloc:
        global TRACEMALLOC_ENABLED
        TRACEMALLOC_ENABLED = True

    if args.probe:
        out = run_probe(reps=args.reps, n_comments=args.n)
        print("\n=== PROBE RESULT ===")
        print(json.dumps({k: v for k, v in out.items() if k != "reps_detail"}, indent=2))
        for r in out["reps_detail"]:
            print(f"  rep {r['rep']}: {r['checks']}")
        return
    if args.size:
        run_size(args.size, args.reps, gate_on=args.gate_on)
        return
    if args.api_leg:
        run_api_leg(args.api_leg, timeout=args.timeout)
        return
    if args.concurrency:
        run_concurrency_checks(args.n)
        return
    if args.integrity:
        live_db_integrity_check()
        return
    if args.assemble:
        assemble_report()
        return
    parser.error("pick one of --probe/--size/--api-leg/--concurrency/--integrity/--assemble")


if __name__ == "__main__":
    main()
