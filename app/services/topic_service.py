"""Transcript preprocessing, BERTopic/fallback clustering, labeling, and span extraction.

Stage 4 of Module A, Phase 3:
- Derived in-memory NLP preprocessing (preserves DB text & timestamps intact).
- Reuses Stage 3 EmbeddingService & Stage 2 SQLite embedding cache.
- Uses tuned, seeded BERTopic (UMAP + HDBSCAN + c-TF-IDF) for N >= min_segments.
- Uses AgglomerativeClustering + TF-IDF fallback for smaller transcripts (N < min_segments).
- Explicitly returns insufficient_data / no_topics rather than forcing artificial topics.
- Supports M2M topic_segment_links, configurable non-contiguous span merging, and
  optional Groq label refinement with deterministic local fallback.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sqlalchemy.orm import Session

from app.core.exceptions import PodLensError
from app.database import repository
from app.models.database_models import (
    PodcastTopic,
    TranscriptProcessingRun,
    TranscriptProcessingStatus,
    TranscriptSegment,
)
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_BRACKET_ANNOTATION_RE = re.compile(
    r"\[(?:music|applause|laughter|cheering|silence|crosstalk|inaudible|[^\]]{1,24}:?)\]|\((?:music|applause|laughter|crosstalk|inaudible)\)",
    re.IGNORECASE,
)
_LEADING_TIMESTAMP_RE = re.compile(r"^\s*\[?\d{1,2}:\d{2}(?::\d{2})?\]?\s*[-:]?\s*")
_SPEAKER_PREFIX_RE = re.compile(
    r"^\s*(?:speaker\s*\d+|host|guest(?:\s*\d+)?|interviewer|interviewee|[A-Z][A-Za-z0-9_. ]{1,24}):\s+"
)
_REPEAT_WORD_RE = re.compile(r"\b(\w+)(\s+\1\b)+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

_PODCAST_FILLER_WORDS = frozenset(
    {
        "yeah",
        "yes",
        "no",
        "okay",
        "ok",
        "uh",
        "um",
        "hmm",
        "mm",
        "ah",
        "oh",
        "like",
        "know",
        "right",
        "really",
        "actually",
        "basically",
        "literally",
        "obviously",
        "totally",
        "definitely",
        "sort",
        "kind",
        "gonna",
        "wanna",
        "gotta",
        "think",
        "mean",
        "just",
        "thing",
        "things",
        "lot",
        "people",
        "way",
        "say",
        "said",
        "going",
        "want",
    }
)
PODCAST_STOPWORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS) | _PODCAST_FILLER_WORDS


def preprocess_segment_for_nlp(text: str) -> str:
    """Clean caption noise for embeddings/keywords without altering stored DB segment text."""
    cleaned = _HTML_TAG_RE.sub(" ", text or "")
    cleaned = _BRACKET_ANNOTATION_RE.sub(" ", cleaned)
    cleaned = _LEADING_TIMESTAMP_RE.sub("", cleaned)
    cleaned = _SPEAKER_PREFIX_RE.sub("", cleaned)
    cleaned = _REPEAT_WORD_RE.sub(r"\1", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def compute_transcript_content_hash(
    segments: list[TranscriptSegment], timestamp_available: bool
) -> str:
    """Deterministic SHA-256 fingerprint of ordered segment text & timestamps."""
    payload = {
        "timestamp_available": bool(timestamp_available),
        "segments": [
            [
                int(s.segment_index),
                s.start_seconds,
                s.end_seconds,
                s.text,
            ]
            for s in segments
        ],
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_topic_discussion_spans(
    segments: list[TranscriptSegment],
    *,
    timestamp_available: bool,
    merge_gap_seconds: float = 90.0,
) -> tuple[float | None, float | None, list[dict]]:
    """Preserve non-contiguous discussion intervals for a topic's linked segments.

    Separates discussions whenever the silence/topic gap exceeds `merge_gap_seconds`.
    Returns `(earliest_start, latest_end, spans_list)` or `(None, None, [])` when
    reliable timestamps are unavailable.
    """
    if not timestamp_available or not segments:
        return None, None, []

    timed = [
        s
        for s in segments
        if s.start_seconds is not None and s.end_seconds is not None
    ]
    if not timed:
        return None, None, []

    ordered = sorted(
        timed,
        key=lambda s: (float(s.start_seconds or 0.0), float(s.end_seconds or 0.0), int(s.segment_index)),
    )
    gap_limit = max(0.0, float(merge_gap_seconds))

    spans: list[dict] = []
    cur_start = float(ordered[0].start_seconds)  # type: ignore[arg-type]
    cur_end = float(ordered[0].end_seconds)  # type: ignore[arg-type]
    cur_indices = [int(ordered[0].segment_index)]

    for seg in ordered[1:]:
        seg_start = float(seg.start_seconds)  # type: ignore[arg-type]
        seg_end = float(seg.end_seconds)  # type: ignore[arg-type]
        if seg_start - cur_end <= gap_limit:
            cur_end = max(cur_end, seg_end)
            cur_indices.append(int(seg.segment_index))
        else:
            spans.append(
                {
                    "start_seconds": round(cur_start, 3),
                    "end_seconds": round(cur_end, 3),
                    "segment_indices": cur_indices,
                }
            )
            cur_start = seg_start
            cur_end = seg_end
            cur_indices = [int(seg.segment_index)]

    spans.append(
        {
            "start_seconds": round(cur_start, 3),
            "end_seconds": round(cur_end, 3),
            "segment_indices": cur_indices,
        }
    )

    overall_start = spans[0]["start_seconds"]
    overall_end = max(sp["end_seconds"] for sp in spans)
    return overall_start, overall_end, spans


def _build_local_topic_label(keywords: list[str], fallback_idx: int) -> str:
    """Construct a readable, non-redundant title-cased label from local c-TF-IDF keywords."""
    chosen: list[str] = []
    seen_tokens: set[str] = set()
    for kw in keywords:
        words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", kw)]
        if not words:
            continue
        if any(w in seen_tokens for w in words) and len(words) == 1:
            continue
        chosen.append(kw.strip().title())
        seen_tokens.update(words)
        if len(chosen) >= 2:
            break
    if not chosen:
        return f"Topic {fallback_idx + 1}"
    if len(chosen) == 1:
        return chosen[0]
    return f"{chosen[0]} & {chosen[1]}"


def _extract_class_tfidf_keywords(
    cluster_docs: dict[int, list[str]],
    *,
    max_keywords: int = 8,
) -> dict[int, list[str]]:
    """Compute local class-based TF-IDF keywords for Fallback / merged clusters."""
    if not cluster_docs:
        return {}

    cluster_ids = sorted(cluster_docs.keys())
    aggregated = [" ".join(cluster_docs[cid]).strip() for cid in cluster_ids]
    if not any(aggregated):
        return {cid: [] for cid in cluster_ids}

    stopwords = list(PODCAST_STOPWORDS)
    if len(cluster_ids) >= 2:
        try:
            vec = TfidfVectorizer(
                stop_words=stopwords,
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.95 if len(cluster_ids) > 2 else 1.0,
            )
            tfidf = vec.fit_transform(aggregated)
            terms = vec.get_feature_names_out()
            out: dict[int, list[str]] = {}
            for row_idx, cid in enumerate(cluster_ids):
                scores = tfidf[row_idx].toarray().ravel()
                top_pos = np.argsort(scores)[::-1]
                kws = [str(terms[j]) for j in top_pos if scores[j] > 0][:max_keywords]
                out[cid] = kws
            return out
        except ValueError:
            pass

    # Single-cluster or sparse-vocab fallback
    try:
        vec = CountVectorizer(stop_words=stopwords, ngram_range=(1, 2), min_df=1)
        counts = vec.fit_transform(aggregated)
        terms = vec.get_feature_names_out()
        out = {}
        for row_idx, cid in enumerate(cluster_ids):
            row_vals = counts[row_idx].toarray().ravel()
            top_pos = np.argsort(row_vals)[::-1]
            out[cid] = [str(terms[j]) for j in top_pos if row_vals[j] > 0][:max_keywords]
        return out
    except ValueError:
        return {cid: [] for cid in cluster_ids}


def _truncate_excerpt(text: str, max_chars: int = 300) -> str:
    clean = _WHITESPACE_RE.sub(" ", text or "").strip()
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


@dataclass(frozen=True)
class ExtractedTopicItem:
    topic_index: int
    label: str
    keywords: list[str]
    representative_excerpt: str | None
    start_seconds: float | None
    end_seconds: float | None
    segment_count: int
    segment_indices: list[int]
    discussion_spans: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class TopicExtractionResult:
    transcript_id: int
    status: str  # "completed" | "insufficient_data" | "no_topics" | "failed"
    clustering_method: str  # "bertopic" | "agglomerative_fallback" | "insufficient_data" | "cached"
    algorithm_version: str
    content_hash: str
    topics: list[ExtractedTopicItem] = field(default_factory=list)
    outlier_segment_indices: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reused_cached: bool = False
    llm_refined: bool = False
    processing_run_id: int | None = None


class TopicExtractionError(PodLensError):
    """Raised when unrecoverable topic extraction errors occur."""


class TopicExtractionService:
    """Discovers grounded podcast topics from cached segment embeddings."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        bertopic_min_segments: int = 15,
        clustering_algorithm_version: str = "v1.0",
        random_state: int = 42,
        min_cluster_size: int = 3,
        multi_assign_min_similarity: float = 0.48,
        multi_assign_ratio_threshold: float = 0.85,
        multi_assign_max_per_segment: int = 2,
        outlier_recovery_min_similarity: float = 0.45,
        small_agglomerative_distance_threshold: float = 0.50,
        span_merge_gap_seconds: float = 90.0,
        max_keywords: int = 8,
        llm_refine_labels: bool = True,
        llm_api_key: str | None = None,
        llm_model: str = "openai/gpt-oss-120b",
        llm_api_base: str | None = "https://api.groq.com/openai/v1",
        llm_timeout_seconds: float = 20.0,
        label_refiner_override: Callable[[list[dict]], dict[int, str]] | None = None,
        bertopic_runner_override: Callable[[list[str], np.ndarray], tuple[list[int], dict[int, list[str]]]] | None = None,
    ) -> None:
        self._embedding_service = embedding_service
        self._bertopic_min_segments = max(3, int(bertopic_min_segments))
        self._clustering_algorithm_version = clustering_algorithm_version
        self._random_state = int(random_state)
        self._min_cluster_size = max(2, int(min_cluster_size))
        self._multi_assign_min_similarity = float(multi_assign_min_similarity)
        self._multi_assign_ratio_threshold = float(multi_assign_ratio_threshold)
        self._multi_assign_max_per_segment = max(1, int(multi_assign_max_per_segment))
        self._outlier_recovery_min_similarity = float(outlier_recovery_min_similarity)
        self._small_distance_threshold = float(small_agglomerative_distance_threshold)
        self._span_merge_gap_seconds = max(0.0, float(span_merge_gap_seconds))
        self._max_keywords = max(1, int(max_keywords))
        self._llm_refine_labels = bool(llm_refine_labels)
        self._llm_api_key = llm_api_key
        self._llm_model = llm_model
        self._llm_api_base = llm_api_base
        self._llm_timeout_seconds = float(llm_timeout_seconds)
        self._label_refiner_override = label_refiner_override
        self._bertopic_runner_override = bertopic_runner_override

    def _algorithm_identifier(self) -> str:
        return f"topic-{self._clustering_algorithm_version}"

    def _config_snapshot(self, resolved_revision: str) -> dict:
        return {
            "embedding_model": self._embedding_service.model_name,
            "embedding_revision": resolved_revision,
            "embedding_dim": self._embedding_service.expected_dim,
            "bertopic_min_segments": self._bertopic_min_segments,
            "clustering_algorithm_version": self._clustering_algorithm_version,
            "random_state": self._random_state,
            "min_cluster_size": self._min_cluster_size,
            "multi_assign_min_similarity": self._multi_assign_min_similarity,
            "multi_assign_ratio_threshold": self._multi_assign_ratio_threshold,
            "multi_assign_max_per_segment": self._multi_assign_max_per_segment,
            "outlier_recovery_min_similarity": self._outlier_recovery_min_similarity,
            "small_agglomerative_distance_threshold": self._small_distance_threshold,
            "span_merge_gap_seconds": self._span_merge_gap_seconds,
            "max_keywords": self._max_keywords,
            "llm_refine_labels": self._llm_refine_labels,
        }

    def _cluster_with_bertopic(
        self, docs: list[str], embeddings: np.ndarray
    ) -> tuple[list[int], dict[int, list[str]]]:
        """Run seeded BERTopic (UMAP + HDBSCAN + c-TF-IDF) using pre-computed embeddings."""
        if self._bertopic_runner_override is not None:
            return self._bertopic_runner_override(docs, embeddings)

        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from umap import UMAP

        n_docs = len(docs)
        n_neighbors = min(15, max(3, n_docs // 5))
        n_components = min(5, max(2, n_docs - 2))
        eff_min_cluster = max(
            self._min_cluster_size,
            min(10, max(self._min_cluster_size, n_docs // 18)),
        )
        eff_min_cluster = min(eff_min_cluster, max(2, n_docs // 2))
        min_samples = max(1, min(2, eff_min_cluster - 1))

        umap_model = UMAP(
            n_neighbors=n_neighbors,
            n_components=n_components,
            min_dist=0.0,
            metric="cosine",
            random_state=self._random_state,
        )
        hdbscan_model = HDBSCAN(
            min_cluster_size=eff_min_cluster,
            min_samples=min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=False,
        )

        min_df = 2 if n_docs >= 40 else 1
        max_df = 0.95 if n_docs >= 10 else 1.0
        for cur_min_df, cur_max_df in ((min_df, max_df), (1, 1.0)):
            vec_model = CountVectorizer(
                stop_words=list(PODCAST_STOPWORDS),
                ngram_range=(1, 2),
                min_df=cur_min_df,
                max_df=cur_max_df,
            )
            topic_model = BERTopic(
                umap_model=umap_model,
                hdbscan_model=hdbscan_model,
                vectorizer_model=vec_model,
                top_n_words=self._max_keywords,
                calculate_probabilities=False,
                verbose=False,
            )
            try:
                raw_topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)
                break
            except ValueError as exc:
                if "no terms remain" in str(exc).lower() and cur_min_df > 1:
                    continue
                raise

        topics_list = [int(t) for t in raw_topics]
        keywords_by_topic: dict[int, list[str]] = {}
        for tid in set(topics_list):
            if tid < 0:
                continue
            word_scores = topic_model.get_topic(tid) or []
            keywords_by_topic[tid] = [
                str(w).strip() for w, _score in word_scores if str(w).strip()
            ][: self._max_keywords]
        return topics_list, keywords_by_topic

    def _cluster_small_transcript(
        self, docs: list[str], embeddings: np.ndarray
    ) -> tuple[list[int], dict[int, list[str]]]:
        """Agglomerative cosine clustering + TF-IDF keywords for smaller transcripts (3 <= N < min)."""
        n_docs = len(docs)
        if n_docs < 3:
            return [-1] * n_docs, {}

        agg = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self._small_distance_threshold,
            metric="cosine",
            linkage="average",
        )
        raw_labels = [int(x) for x in agg.fit_predict(embeddings)]

        # Require >= 2 segments in a cluster to qualify as a valid topic (never force singletons!)
        counts: dict[int, int] = {}
        for lbl in raw_labels:
            counts[lbl] = counts.get(lbl, 0) + 1

        eff_min_size = min(self._min_cluster_size, max(2, n_docs // 3))
        eff_min_size = max(2, eff_min_size)
        valid_clusters = sorted(lbl for lbl, cnt in counts.items() if cnt >= eff_min_size)
        if not valid_clusters:
            return [-1] * n_docs, {}

        remap = {old: idx for idx, old in enumerate(valid_clusters)}
        mapped_labels = [remap.get(lbl, -1) for lbl in raw_labels]

        docs_by_topic: dict[int, list[str]] = {}
        for idx, tid in enumerate(mapped_labels):
            if tid >= 0:
                docs_by_topic.setdefault(tid, []).append(docs[idx])

        keywords_by_topic = _extract_class_tfidf_keywords(
            docs_by_topic, max_keywords=self._max_keywords
        )
        return mapped_labels, keywords_by_topic

    def _refine_labels_with_llm(
        self, draft_topics: list[dict]
    ) -> tuple[dict[int, str], bool, str | None]:
        """Optionally polish topic labels via a single compact Groq JSON call."""
        if not self._llm_refine_labels or not draft_topics:
            return {}, False, None

        if self._label_refiner_override is not None:
            try:
                refined = self._label_refiner_override(draft_topics)
                cleaned = {
                    int(k): str(v).strip()[:80]
                    for k, v in (refined or {}).items()
                    if str(v).strip()
                }
                return cleaned, bool(cleaned), None
            except Exception as exc:
                msg = f"Optional topic label refinement failed (kept local keyword labels): {exc}"
                logger.warning(msg)
                return {}, False, msg

        if not (self._llm_api_key and self._llm_api_key.strip()):
            return {}, False, None

        try:
            from openai import OpenAI

            kwargs = {
                "api_key": self._llm_api_key.strip(),
                "timeout": self._llm_timeout_seconds,
            }
            if self._llm_api_base:
                kwargs["base_url"] = self._llm_api_base
            client = OpenAI(**kwargs)

            compact_items = [
                {
                    "topic_index": item["topic_index"],
                    "keywords": item["keywords"][:6],
                    "excerpt": _truncate_excerpt(item.get("representative_excerpt") or "", 180),
                }
                for item in draft_topics[:25]
            ]
            prompt = (
                "Generate concise, accurate 2-5 word titles for these podcast topics based ONLY on the provided "
                "keywords and excerpts. Do not invent facts. Return strict JSON: "
                '{"labels": [{"topic_index": 0, "label": "..."}]}\n\n'
                f"Topics:\n{json.dumps(compact_items, ensure_ascii=True)}"
            )
            resp = client.chat.completions.create(
                model=self._llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You return only valid JSON topic titles grounded in provided podcast excerpts.",
                    },
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
                max_completion_tokens=450,
                timeout=self._llm_timeout_seconds,
            )
            raw_content = resp.choices[0].message.content if resp.choices else None
            if not raw_content:
                return {}, False, "LLM label refinement returned empty content; kept local labels."
            parsed = json.loads(raw_content)
            valid_indices = {int(item["topic_index"]) for item in draft_topics}
            cleaned: dict[int, str] = {}
            for entry in parsed.get("labels", []) or []:
                if not isinstance(entry, dict):
                    continue
                t_idx = entry.get("topic_index")
                lbl = str(entry.get("label") or "").strip()
                if isinstance(t_idx, int) and t_idx in valid_indices and lbl:
                    cleaned[t_idx] = _WHITESPACE_RE.sub(" ", lbl)[:80]
            return cleaned, bool(cleaned), None
        except Exception as exc:
            msg = f"Optional Groq topic label refinement failed (kept local keyword labels): {exc}"
            logger.warning(msg)
            return {}, False, msg

    def _build_cached_result(
        self,
        db: Session,
        transcript,
        run: TranscriptProcessingRun,
        segments: list[TranscriptSegment],
    ) -> TopicExtractionResult:
        stored_topics = repository.get_topics_for_transcript(db, transcript.id)
        topic_items: list[ExtractedTopicItem] = []
        linked_seg_indices: set[int] = set()

        for topic_row in stored_topics:
            linked_segs = repository.get_segments_for_topic(db, topic_row.id)
            seg_indices = [int(s.segment_index) for s in linked_segs]
            linked_seg_indices.update(seg_indices)
            start_s, end_s, spans = build_topic_discussion_spans(
                linked_segs,
                timestamp_available=transcript.timestamp_available,
                merge_gap_seconds=self._span_merge_gap_seconds,
            )
            try:
                kws = json.loads(topic_row.keywords_json or "[]")
            except json.JSONDecodeError:
                kws = []
            topic_items.append(
                ExtractedTopicItem(
                    topic_index=topic_row.topic_index,
                    label=topic_row.label,
                    keywords=[str(k) for k in kws],
                    representative_excerpt=topic_row.representative_excerpt,
                    start_seconds=start_s if start_s is not None else topic_row.start_seconds,
                    end_seconds=end_s if end_s is not None else topic_row.end_seconds,
                    segment_count=topic_row.segment_count,
                    segment_indices=seg_indices,
                    discussion_spans=spans,
                )
            )

        outliers = [
            int(s.segment_index)
            for s in segments
            if int(s.segment_index) not in linked_seg_indices
        ]
        try:
            warnings = json.loads(run.warnings_json or "[]")
        except json.JSONDecodeError:
            warnings = []

        return TopicExtractionResult(
            transcript_id=transcript.id,
            status=run.topics_status,
            clustering_method="cached",
            algorithm_version=run.algorithm_version,
            content_hash=run.content_hash,
            topics=topic_items,
            outlier_segment_indices=outliers,
            warnings=[str(w) for w in warnings],
            reused_cached=True,
            llm_refined=False,
            processing_run_id=run.id,
        )

    def extract_topics_for_transcript(
        self,
        db: Session,
        transcript_id: int,
        *,
        force_reprocess: bool = False,
        manage_run_record: bool = True,
    ) -> TopicExtractionResult:
        """Run incremental topic extraction & persistence for the given transcript_id."""
        transcript = repository.get_transcript_by_id(db, transcript_id)
        if transcript is None:
            raise ValueError(f"Transcript '{transcript_id}' does not exist.")

        segments = repository.get_transcript_segments(db, transcript_id)
        content_hash = compute_transcript_content_hash(
            segments, transcript.timestamp_available
        )
        algo_id = self._algorithm_identifier()

        # Preprocess derived texts cleanly without modifying stored DB segments
        non_empty_indices: list[int] = []
        derived_texts_by_id: dict[int, str] = {}
        for i, seg in enumerate(segments):
            nlp_txt = preprocess_segment_for_nlp(seg.text)
            if nlp_txt:
                non_empty_indices.append(i)
                derived_texts_by_id[seg.id] = nlp_txt

        # Check incremental cache before doing embedding/clustering work
        if len(non_empty_indices) < 3:
            if not force_reprocess:
                latest_run = repository.get_latest_successful_processing_run(
                    db,
                    transcript_id,
                    content_hash=content_hash,
                    algorithm_version=algo_id,
                )
                if (
                    latest_run is not None
                    and latest_run.topics_status == "insufficient_data"
                    and len(repository.get_topics_for_transcript(db, transcript_id)) == 0
                ):
                    return self._build_cached_result(db, transcript, latest_run, segments)
            resolved_rev = "not_applicable"
        else:
            resolved_rev = self._embedding_service.resolve_revision()
            if not force_reprocess:
                expected_snap = self._config_snapshot(resolved_rev)
                latest_run = repository.get_latest_successful_processing_run(
                    db,
                    transcript_id,
                    content_hash=content_hash,
                    algorithm_version=algo_id,
                )
                if latest_run is not None and latest_run.topics_status in (
                    "completed",
                    "no_topics",
                ):
                    try:
                        prev_snap = json.loads(latest_run.config_snapshot_json or "{}")
                    except json.JSONDecodeError:
                        prev_snap = {}
                    if prev_snap == expected_snap:
                        stored_topics = repository.get_topics_for_transcript(db, transcript_id)
                        if (
                            latest_run.topics_status == "no_topics"
                            and len(stored_topics) == 0
                        ) or (
                            latest_run.topics_status == "completed" and len(stored_topics) > 0
                        ):
                            return self._build_cached_result(
                                db, transcript, latest_run, segments
                            )

        snap = self._config_snapshot(resolved_rev)
        run_row: TranscriptProcessingRun | None = None
        if manage_run_record:
            run_row = repository.create_transcript_processing_run(
                db,
                transcript_id,
                content_hash=content_hash,
                algorithm_version=algo_id,
                config_snapshot=snap,
                force_reprocess=force_reprocess,
            )
            db.flush()

        warnings: list[str] = []

        try:
            # Handle empty or N <= 2 transcripts explicitly (no artificial topics!)
            if len(non_empty_indices) < 3:
                msg = (
                    "Transcript contains insufficient segments "
                    f"({len(non_empty_indices)}) for meaningful topic extraction."
                )
                warnings.append(msg)
                repository.replace_topics_for_transcript(
                    db, transcript, [], topic_segment_map={}
                )
                if run_row is not None:
                    repository.update_transcript_processing_run(
                        db,
                        run_row,
                        status=TranscriptProcessingStatus.COMPLETED,
                        topic_count=0,
                        topics_status="insufficient_data",
                        summary_status="pending",
                        warnings=warnings,
                    )
                db.flush()
                return TopicExtractionResult(
                    transcript_id=transcript_id,
                    status="insufficient_data",
                    clustering_method="insufficient_data",
                    algorithm_version=algo_id,
                    content_hash=content_hash,
                    topics=[],
                    outlier_segment_indices=[int(s.segment_index) for s in segments],
                    warnings=warnings,
                    reused_cached=False,
                    processing_run_id=run_row.id if run_row else None,
                )

            if run_row is not None:
                repository.update_transcript_processing_run(
                    db, run_row, status=TranscriptProcessingStatus.EMBEDDING
                )

            # Reuse Stage 3 EmbeddingService & Stage 2 SQLite cache
            emb_result = self._embedding_service.embed_transcript_segments(
                db,
                transcript_id,
                texts_by_segment_id=derived_texts_by_id,
                fail_on_batch_error=True,
            )

            active_segments = [segments[i] for i in non_empty_indices]
            active_docs = [derived_texts_by_id[s.id] for s in active_segments]
            active_matrix = np.vstack(
                [emb_result.vectors_by_segment_id[s.id] for s in active_segments]
            ).astype(np.float32, copy=False)

            if run_row is not None:
                repository.update_transcript_processing_run(
                    db, run_row, status=TranscriptProcessingStatus.CLUSTERING
                )

            # Select BERTopic vs small-transcript fallback
            n_active = len(active_segments)
            if n_active >= self._bertopic_min_segments:
                clustering_method = "bertopic"
                try:
                    raw_labels, keywords_by_topic = self._cluster_with_bertopic(
                        active_docs, active_matrix
                    )
                except Exception as exc:
                    warnings.append(
                        f"BERTopic clustering fell back to agglomerative clustering: {exc}"
                    )
                    clustering_method = "agglomerative_fallback"
                    raw_labels, keywords_by_topic = self._cluster_small_transcript(
                        active_docs, active_matrix
                    )
            else:
                clustering_method = "agglomerative_fallback"
                raw_labels, keywords_by_topic = self._cluster_small_transcript(
                    active_docs, active_matrix
                )

            # Check if any meaningful topics were formed
            valid_cluster_ids = sorted(tid for tid in set(raw_labels) if tid >= 0)
            if not valid_cluster_ids:
                warnings.append(
                    "No coherent topic clusters exceeded minimum cluster size; segments marked as unclustered."
                )
                repository.replace_topics_for_transcript(
                    db, transcript, [], topic_segment_map={}
                )
                if run_row is not None:
                    repository.update_transcript_processing_run(
                        db,
                        run_row,
                        status=TranscriptProcessingStatus.COMPLETED,
                        topic_count=0,
                        topics_status="no_topics",
                        summary_status="pending",
                        warnings=warnings,
                    )
                db.flush()
                return TopicExtractionResult(
                    transcript_id=transcript_id,
                    status="no_topics",
                    clustering_method=clustering_method,
                    algorithm_version=algo_id,
                    content_hash=content_hash,
                    topics=[],
                    outlier_segment_indices=[int(s.segment_index) for s in segments],
                    warnings=warnings,
                    reused_cached=False,
                    processing_run_id=run_row.id if run_row else None,
                )

            # Compute normalized topic centroids from assigned core members
            centroids: dict[int, np.ndarray] = {}
            core_members: dict[int, list[int]] = {cid: [] for cid in valid_cluster_ids}
            for pos, cid in enumerate(raw_labels):
                if cid >= 0:
                    core_members[cid].append(pos)

            for cid, member_positions in core_members.items():
                mean_vec = active_matrix[member_positions].mean(axis=0)
                norm = float(np.linalg.norm(mean_vec))
                centroids[cid] = (mean_vec / norm) if norm > 1e-12 else mean_vec

            centroid_cids = sorted(centroids.keys())
            centroid_matrix = np.vstack([centroids[cid] for cid in centroid_cids]).astype(
                np.float32, copy=False
            )
            # Cosine similarity matrix (N_active, K) because both sides are L2-normalized
            sim_matrix = active_matrix @ centroid_matrix.T

            # Assign segments to 0, 1, or multiple topics while guarding against UMAP kNN noise absorption
            linked_by_cid: dict[int, list[int]] = {cid: [] for cid in centroid_cids}
            outlier_positions: list[int] = []
            min_core_similarity = min(0.35, self._outlier_recovery_min_similarity)

            for pos in range(n_active):
                sims = sim_matrix[pos]
                assigned: list[int] = []
                primary_cid = raw_labels[pos]
                max_idx = int(np.argmax(sims))
                max_sim = float(sims[max_idx])

                if primary_cid >= 0:
                    primary_col = centroid_cids.index(primary_cid)
                    if float(sims[primary_col]) >= min_core_similarity:
                        assigned.append(primary_cid)
                    elif max_sim >= self._outlier_recovery_min_similarity:
                        assigned.append(centroid_cids[max_idx])
                elif max_sim >= self._outlier_recovery_min_similarity:
                    assigned.append(centroid_cids[max_idx])

                if not assigned:
                    outlier_positions.append(pos)
                    continue

                # Secondary multi-topic links when cosine similarity passes threshold & ratio
                ranked_indices = np.argsort(sims)[::-1]
                for k_idx in ranked_indices:
                    if len(assigned) >= self._multi_assign_max_per_segment:
                        break
                    cand_cid = centroid_cids[int(k_idx)]
                    cand_sim = float(sims[int(k_idx)])
                    if cand_cid in assigned:
                        continue
                    if (
                        cand_sim >= self._multi_assign_min_similarity
                        and cand_sim >= self._multi_assign_ratio_threshold * max_sim
                    ):
                        assigned.append(cand_cid)

                for cid in assigned:
                    linked_by_cid[cid].append(pos)

            # Filter non-empty topics and sort chronologically by earliest appearance
            surviving_cids = [cid for cid in centroid_cids if linked_by_cid[cid]]
            if not surviving_cids:
                warnings.append(
                    "No coherent topic clusters met semantic cohesion thresholds; segments marked as unclustered."
                )
                repository.replace_topics_for_transcript(
                    db, transcript, [], topic_segment_map={}
                )
                if run_row is not None:
                    repository.update_transcript_processing_run(
                        db,
                        run_row,
                        status=TranscriptProcessingStatus.COMPLETED,
                        topic_count=0,
                        topics_status="no_topics",
                        summary_status="pending",
                        warnings=warnings,
                    )
                db.flush()
                return TopicExtractionResult(
                    transcript_id=transcript_id,
                    status="no_topics",
                    clustering_method=clustering_method,
                    algorithm_version=algo_id,
                    content_hash=content_hash,
                    topics=[],
                    outlier_segment_indices=[int(s.segment_index) for s in segments],
                    warnings=warnings,
                    reused_cached=False,
                    processing_run_id=run_row.id if run_row else None,
                )

            surviving_cids.sort(
                key=lambda cid: int(active_segments[linked_by_cid[cid][0]].segment_index)
            )

            # Build topic drafts with representative excerpts and non-contiguous discussion spans
            draft_payloads: list[dict] = []
            topic_seg_map: dict[int, list[int]] = {}
            spans_by_new_idx: dict[int, list[dict]] = {}

            for new_idx, old_cid in enumerate(surviving_cids):
                positions = sorted(set(linked_by_cid[old_cid]))
                linked_segs = [active_segments[p] for p in positions]
                seg_indices = [int(s.segment_index) for s in linked_segs]

                # Choose representative excerpt closest to centroid (prefers core cluster members)
                cid_col = centroid_cids.index(old_cid)
                rep_candidates = core_members.get(old_cid) or positions
                best_pos = max(rep_candidates, key=lambda p: float(sim_matrix[p, cid_col]))
                rep_excerpt = _truncate_excerpt(active_segments[best_pos].text, 300)

                keywords = keywords_by_topic.get(old_cid, [])
                if not keywords:
                    keywords = _extract_class_tfidf_keywords(
                        {old_cid: [active_docs[p] for p in positions]},
                        max_keywords=self._max_keywords,
                    ).get(old_cid, [])

                start_s, end_s, spans = build_topic_discussion_spans(
                    linked_segs,
                    timestamp_available=transcript.timestamp_available,
                    merge_gap_seconds=self._span_merge_gap_seconds,
                )
                spans_by_new_idx[new_idx] = spans
                topic_seg_map[new_idx] = seg_indices

                draft_payloads.append(
                    {
                        "topic_index": new_idx,
                        "label": _build_local_topic_label(keywords, new_idx),
                        "keywords": keywords[: self._max_keywords],
                        "representative_excerpt": rep_excerpt,
                        "start_seconds": start_s,
                        "end_seconds": end_s,
                        "segment_count": len(seg_indices),
                    }
                )

            # Optional Groq LLM label refinement (strictly non-blocking!)
            refined_map, llm_refined, refine_warn = self._refine_labels_with_llm(draft_payloads)
            if refine_warn:
                warnings.append(refine_warn)
            for item in draft_payloads:
                if item["topic_index"] in refined_map:
                    item["label"] = refined_map[item["topic_index"]]

            # Persist atomically through existing Stage 1/2 repository helper
            repository.replace_topics_for_transcript(
                db,
                transcript,
                draft_payloads,
                topic_segment_map=topic_seg_map,
            )

            if run_row is not None:
                repository.update_transcript_processing_run(
                    db,
                    run_row,
                    status=TranscriptProcessingStatus.COMPLETED,
                    topic_count=len(draft_payloads),
                    topics_status="completed",
                    summary_status="pending",
                    warnings=warnings,
                )
            db.flush()

            extracted_items = [
                ExtractedTopicItem(
                    topic_index=d["topic_index"],
                    label=d["label"],
                    keywords=d["keywords"],
                    representative_excerpt=d["representative_excerpt"],
                    start_seconds=d["start_seconds"],
                    end_seconds=d["end_seconds"],
                    segment_count=d["segment_count"],
                    segment_indices=topic_seg_map[d["topic_index"]],
                    discussion_spans=spans_by_new_idx[d["topic_index"]],
                )
                for d in draft_payloads
            ]
            empty_seg_indices = [
                int(segments[i].segment_index)
                for i in range(len(segments))
                if i not in set(non_empty_indices)
            ]
            all_outliers = sorted(
                empty_seg_indices
                + [int(active_segments[p].segment_index) for p in outlier_positions]
            )

            return TopicExtractionResult(
                transcript_id=transcript_id,
                status="completed",
                clustering_method=clustering_method,
                algorithm_version=algo_id,
                content_hash=content_hash,
                topics=extracted_items,
                outlier_segment_indices=all_outliers,
                warnings=warnings,
                reused_cached=False,
                llm_refined=llm_refined,
                processing_run_id=run_row.id if run_row else None,
            )
        except Exception as exc:
            if run_row is not None:
                try:
                    repository.update_transcript_processing_run(
                        db,
                        run_row,
                        status=TranscriptProcessingStatus.FAILED,
                        topics_status="failed",
                        error_message=str(exc),
                        warnings=warnings,
                    )
                    db.flush()
                except Exception:
                    pass
            raise TopicExtractionError(f"Topic extraction failed for transcript {transcript_id}: {exc}") from exc
