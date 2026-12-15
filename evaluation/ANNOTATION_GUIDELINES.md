# Phase 4 Stage 7 — Blind Comment-to-Transcript Annotation Guidelines

1. **Blind Annotation Rule:** Annotate strictly from `comment_text` and the numbered transcript segments (`*_segments.json`). Never inspect system predictions, similarity scores, or model outputs before labeling.
2. **Relevant Segments (`gold_relevant_segment_ids`):** Include every `segment_id` that the comment directly discusses, answers, quotes, or references by timestamp. Leave `[]` for generic praise, spam, off-topic remarks, or hard negatives.
3. **Primary Segment (`gold_primary_segment_id`):** Pick the single best-matching `segment_id` from `gold_relevant_segment_ids` (or `null` if `gold_relevant_segment_ids` is empty).
4. **Multiple Relevant Segments (`multiple_relevant_segments`):** Include all relevant segment IDs (`>= 2`) when a comment spans multiple distinct segments.
5. **Explicit Timestamps (`explicit_timestamp`):** Record `explicit_timestamp_seconds` (e.g. `1:23` -> `83.0`) and label the segment(s) covering that moment.
6. **Hard Negatives (`hard_negatives`):** Comments sharing keywords or entities with a segment without actually referring to that segment's claim/discussion (`gold_relevant_segment_ids = []`).
7. **Ambiguous / Sarcastic / Multilingual (`ambiguous_sarcastic_multilingual`):** Set `is_ambiguous = true` when intent or sarcasm makes relevance uncertain; explain briefly in `annotator_notes`.
8. **TXT Transcripts (`txt_transcript`):** Untimestamped TXT segments have `start_seconds = null` and `end_seconds = null`. Label purely by semantic content.
9. **Delayed Re-Annotation (20%):** Re-annotate ~20% of items after a delay without looking at original labels to compute intra-annotator Cohen's kappa (noting single-annotator limitation).
10. **Dev vs. Held-Out Split Leakage Rule:** Split strictly by **podcast (`video_id`)**, never by comment. Never inspect held-out test labels during threshold calibration or dev error analysis.
