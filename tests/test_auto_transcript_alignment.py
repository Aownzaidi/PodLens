"""The transcript and the alignment prepare themselves; the pages say so.

Two behaviour checks, both run for real under node against a fake clock, a fake
DOM and a stubbed ``PodLensApi``:

1. ``js/alignment.js`` -- the automatic driver. A transcript that is still being
   prepared is checked every three seconds for at most two minutes; once it is
   ready the one alignment run this episode needs is started, exactly once per
   video per page load; a run already going is followed rather than duplicated;
   a transcript is never fetched without a press, because that costs a credit;
   and the Timeline page shows the right sentence and the right (usually
   absent) button for each state.

2. ``js/discovery.js`` -- the column beside the player. The description's own
   chapters stay the first choice; when there are none, the summary's topics
   stand in for them, in time order, with one short line for each of the states
   where there is nothing to press.

Nothing here touches the database, Supabase or the network. ``PodLensApi`` is
replaced outright in the first harness, so there is no ``fetch`` left to reach,
and the second drives only render functions and asserts that no request was
made. Both skip when node is not on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
ALIGNMENT_JS = FRONTEND / "js" / "alignment.js"
DISCOVERY_JS = FRONTEND / "js" / "discovery.js"
INDEX_HTML = FRONTEND / "index.html"
DISCOVERY_HTML = FRONTEND / "discovery.html"


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH; no JavaScript execution available")
    return node


def _run_harness(harness: str, source: Path) -> str:
    completed = subprocess.run(
        [_node(), str(Path(__file__).parent / harness), str(source)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = f"{completed.stdout}\n{completed.stderr}".strip()
    assert completed.returncode == 0, f"{harness} reported:\n{output}"
    return output


# ---------------------------------------------------------------------------
# 1. The automatic driver
# ---------------------------------------------------------------------------


def test_the_automatic_driver_behaves_in_node():
    """Ten scenarios, listed in the harness, all driven through the real module."""
    output = _run_harness("_auto_alignment_harness.js", ALIGNMENT_JS)
    assert "ALL_BEHAVIOUR_CHECKS_PASSED" in output, output


def test_syntax_of_the_changed_modules():
    node = _node()
    for source in (ALIGNMENT_JS, DISCOVERY_JS, FRONTEND / "js" / "app.js"):
        completed = subprocess.run(
            [node, "--check", str(source)], capture_output=True, text=True, timeout=60
        )
        assert completed.returncode == 0, f"{source.name}: {completed.stderr}"


def test_the_driver_never_fetches_a_transcript_by_itself():
    """Fetching captions costs a credit, so only a press may do it.

    Read from the source as well as exercised in the harness: the only callers
    of the acquire endpoint must be the two the reader drives.
    """
    source = ALIGNMENT_JS.read_text(encoding="utf-8")
    callers = [
        line.strip()
        for line in source.splitlines()
        if "acquireTranscriptCaptions" in line
    ]
    assert len(callers) == 2, f"unexpected callers of acquire-captions: {callers}"
    # Neither the driver's tick nor its start routine may be one of them.
    for name in ("async function autoTick(", "async function maybeAutoStart(", "async function autoStartAlignment("):
        start = source.index(name)
        end = source.index("\n  }", start)
        assert "acquireTranscriptCaptions" not in source[start:end], (
            f"{name.strip()} fetches a transcript on its own"
        )


def test_the_driver_keeps_the_views_single_interval():
    """The driver must not add a second interval to the module.

    tests/test_frontend_api_contract.py pins setInterval to exactly one call,
    which is why the driver is built on setTimeout. This states the reason.
    """
    source = ALIGNMENT_JS.read_text(encoding="utf-8")
    assert source.count("setInterval(") == 1
    assert "setTimeout(" in source


def test_the_timeline_page_offers_no_force_cancel_or_refresh():
    """Three controls left the page; their elements stay, hidden, for the wiring."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'id="alignment-retired-controls" hidden' in html, (
        "the retired controls are no longer inside a hidden wrapper"
    )
    retired = html[html.index('id="alignment-retired-controls"') :]
    retired = retired[: retired.index("</div>")]
    for element_id in ("alignment-force-btn", "alignment-cancel-btn", "alignment-refresh-btn"):
        assert element_id in retired, f"#{element_id} escaped the hidden wrapper"
    # The action row carries only the two controls the new states offer.
    row = html[html.index('id="alignment-action-row"') :]
    row = row[: row.index("</div>")]
    assert "alignment-run-btn" in row and "alignment-manage-transcript-btn" in row
    assert "alignment-force-btn" not in row


def test_each_state_has_its_own_words():
    """No state may reach the reader as a blank page or a bare status string."""
    source = ALIGNMENT_JS.read_text(encoding="utf-8")
    for phrase in (
        "Transcript is being prepared. This usually takes less than a minute.",
        "Matching comments to the episode",
        "We could not find an English transcript for this video. You can upload one.",
        "The transcript is taking longer than expected",
    ):
        assert phrase in source, f"the page can no longer say: {phrase}"


# ---------------------------------------------------------------------------
# 2. The Discover column beside the player
# ---------------------------------------------------------------------------


def test_the_chapters_column_behaves_in_node():
    """Six scenarios, listed in the harness, all driven through the real module."""
    output = _run_harness("_chapters_panel_harness.js", DISCOVERY_JS)
    assert "ALL_BEHAVIOUR_CHECKS_PASSED" in output, output


def test_the_chapters_column_lists_only_the_episodes_own_chapters():
    """The AI topics are never listed beside the player.

    This replaces an earlier check that the column fell back to the topics.
    Listing them there put topic labels under "Parsed from YouTube description
    metadata", which is not where they came from, so the fallback was removed
    and the column now offers one line, or one button down to the topic cards.
    """
    source = DISCOVERY_JS.read_text(encoding="utf-8")
    start = source.index("function renderChaptersPanel(")
    end = source.index("\n  }", source.index('empty.textContent = "No timestamps', start))
    body = source[start:end]
    assert "apiJson" not in body and "fetch(" not in body, (
        "the chapters column is making a request of its own"
    )
    # The helpers that built the topic list are gone, not merely unused.
    for gone in ("topicStartTimes", "topicTimeButton", "discovery-topic-times-list"):
        assert gone not in source, f"{gone} still lists AI topics beside the player"

    html = DISCOVERY_HTML.read_text(encoding="utf-8")
    assert 'id="discovery-topic-times-list"' not in html
    assert 'id="discovery-timestamps-see-topics"' in html
    assert "See topics below" in html
    # The count and the source line describe the episode's own chapters, so
    # both must be hideable when there are none.
    assert 'id="discovery-timestamps-source"' in html
    # The button is wired to the scroll (the harness checks what the scroll does).
    assert 'getElementById("discovery-timestamps-see-topics")' in source
    assert "scrollToTopicCards()" in source


def test_opening_an_episode_stops_at_the_player():
    """Point 3: the page must not be sent to its very top on a press."""
    source = DISCOVERY_JS.read_text(encoding="utf-8")
    start = source.index("async function openVideoPlayer(")
    end = source.index("\n  }\n\n  // --- Boot & Event Wiring", start)
    body = source[start:end]
    assert "window.scrollTo({ top: 0" not in body, (
        "opening an episode still jumps to the top of the page"
    )
    assert body.count("scrollPlayerIntoView()") >= 2, (
        "the player is not put back in view once the detail has rendered"
    )
    # scrollPlayerIntoView measures the sticky header rather than assuming it,
    # and goes through scrollWindowTo, which honours reduced motion.
    aligner = source[source.index("function scrollPlayerIntoView(") :]
    aligner = aligner[: aligner.index("\n  }")]
    assert ".site-header" in aligner and "scrollWindowTo(" in aligner
    assert "prefers-reduced-motion" in source


def test_the_summary_wait_no_longer_promises_minutes():
    html = DISCOVERY_HTML.read_text(encoding="utf-8")
    assert "This usually takes less than a minute." in html
    assert "This takes a few minutes." not in html
    # The rest of the sentence is unchanged.
    assert "You can leave this page and come back" in html
