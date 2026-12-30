"""The logo loader, and the popup that names the step a long run is on.

Two things are worth holding still here, and neither is how any of it looks:

  1. the loader can never trap the site. It covers the page before any script
     runs, so if the script that removes it does not run, something else has
     to hand the page back;
  2. closing the progress popup reports less, never does less. It must not
     stop the run behind it, and one run's ending must not close another
     run's popup.

The popup's behaviour is driven through the real module in node; the rest is
read off the files, because what is asserted is what the page is built from.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
LOADER_CSS = FRONTEND / "css" / "loader.css"
PAGE_LOADER_JS = FRONTEND / "js" / "page-loader.js"
PROGRESS_JS = FRONTEND / "js" / "progress-modal.js"
PAGES = ("index.html", "discovery.html", "login.html")


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH; no JavaScript execution available")
    return node


# ---------------------------------------------------------------------------
# 1. The loader must always let go
# ---------------------------------------------------------------------------


def test_the_loader_hands_the_page_back_without_any_script():
    """A blocked or erroring page-loader.js must not leave the site covered.

    The overlay is in the markup already visible, which is what keeps the
    first paint from being a half-built page -- and also what would make a
    script failure fatal. The keyframe is the failsafe, so it is required
    here rather than left as a comment.
    """
    css = LOADER_CSS.read_text(encoding="utf-8")
    rule = css.split(".pl-loader {", 1)[1].split("}", 1)[0]
    assert "animation: pl-loader-failsafe" in rule, (
        "the overlay must carry the failsafe animation, not rely on JS alone"
    )
    keyframes = css.split("@keyframes pl-loader-failsafe {", 1)[1].split("\n}", 1)[0]
    assert "visibility: hidden" in keyframes
    assert "forwards" in rule, "the failsafe must hold, not rewind"


def test_the_loader_is_removed_rather_than_left_invisible():
    """An overlay that is merely transparent still swallows every click."""
    source = PAGE_LOADER_JS.read_text(encoding="utf-8")
    assert "removeChild" in source


def test_the_loader_survives_the_back_forward_cache():
    """A restored page fires neither load nor DOMContentLoaded."""
    source = PAGE_LOADER_JS.read_text(encoding="utf-8")
    assert "pageshow" in source and "persisted" in source


def test_the_loader_navigates_nothing_and_reads_nothing():
    """It shows and hides one element. It is not a gate and not a client."""
    source = PAGE_LOADER_JS.read_text(encoding="utf-8")
    code = "\n".join(
        line for line in source.splitlines() if not line.strip().startswith("//")
    )
    for forbidden in ("fetch(", "location", "sessionStorage", "localStorage"):
        assert forbidden not in code, f"the loader must never touch {forbidden}"


@pytest.mark.parametrize("page", PAGES)
def test_every_page_carries_the_loader_and_its_assets(page: str):
    html = (FRONTEND / page).read_text(encoding="utf-8")
    assert 'id="page-loader"' in html, f"{page} has no loader overlay"
    assert "css/loader.css" in html, f"{page} does not style the loader"
    assert "js/page-loader.js" in html, f"{page} never removes the loader"
    # In <head>, like theme.js: it has to be listening before load fires.
    head = html.split("</head>", 1)[0]
    assert "js/page-loader.js" in head, f"{page} loads the remover too late"


def test_the_loader_holds_the_mark_still():
    """The ring moves; the artwork does not.

    A raster logo spun in place blurs and reads as a stock spinner, which is
    the opposite of why it is the brand mark that is shown here.
    """
    css = LOADER_CSS.read_text(encoding="utf-8")
    mark = css.split(".pl-mark img {", 1)[1].split("}", 1)[0]
    assert "animation" not in mark
    ring = css.split(".pl-ring {", 1)[1].split("}", 1)[0]
    assert "animation: pl-spin" in ring


def test_nothing_spins_for_a_reader_who_asked_for_less_motion():
    css = LOADER_CSS.read_text(encoding="utf-8")
    reduced = css.split("@media (prefers-reduced-motion: reduce) {", 1)[1]
    for selector in (".pl-ring", ".pl-pill-spin"):
        assert selector in reduced, f"{selector} keeps spinning under reduced motion"

    # The trap in the rule above: switching animations off wholesale would
    # take the failsafe with it, and a reader who asked for less motion would
    # be the one person who could get stuck behind the overlay.
    for line in reduced.splitlines():
        stripped = line.strip().rstrip(",").rstrip(" {")
        assert stripped != ".pl-loader", (
            "reduced motion must not disable the overlay's failsafe animation"
        )


# ---------------------------------------------------------------------------
# 2. The progress popup
# ---------------------------------------------------------------------------


def test_the_progress_popup_behaves_in_node():
    """Seven scenarios, listed in the harness, driven through the real module."""
    node = _node()
    completed = subprocess.run(
        [node, str(Path(__file__).parent / "_progress_popup_harness.js"), str(PROGRESS_JS)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = f"{completed.stdout}\n{completed.stderr}".strip()
    assert completed.returncode == 0, f"the popup harness reported:\n{output}"
    assert "ALL_BEHAVIOUR_CHECKS_PASSED" in output, output


def test_closing_the_popup_does_not_reach_the_run():
    """The popup reports; it never drives.

    Nothing in it may cancel, post or poll: the two callers own their runs,
    and a reader who closes a popup has asked to stop watching, not to stop
    the work.
    """
    source = PROGRESS_JS.read_text(encoding="utf-8")
    code = "\n".join(
        line for line in source.splitlines() if not line.strip().startswith("//")
    )
    for forbidden in ("fetch(", "clearInterval", "setInterval", "abort"):
        assert forbidden not in code, f"the popup must never {forbidden}"


def test_the_popup_does_not_trap_the_page_behind_it():
    """It is dismissible and not aria-modal: the run outlasts the watching."""
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    card = html.split('class="pl-progress-card"', 1)[1].split(">", 1)[0]
    assert "aria-modal" not in card, (
        "the page behind stays usable while a run finishes, so this is not a modal"
    )
    assert 'id="progress-close"' in html, "the popup must be closable"
    assert 'id="progress-pill"' in html, "a closed run must still be visible somewhere"


def test_both_long_runs_report_into_the_popup():
    """The analysis pipeline and the alignment run, through their one hub each."""
    app = (FRONTEND / "js" / "app.js").read_text(encoding="utf-8")
    alignment = (FRONTEND / "js" / "alignment.js").read_text(encoding="utf-8")

    panel = app.split("function setStatusPanel(", 1)[1].split("\n  }", 1)[0]
    assert "PodLensProgress.start" in panel and "PodLensProgress.stop" in panel

    progress = alignment.split("function setProgress(", 1)[1].split("\n  }", 1)[0]
    assert "PodLensProgress.start" in progress and "PodLensProgress.stop" in progress


def test_the_in_page_status_cards_still_say_what_they_said():
    """The popup is an addition, not a replacement.

    Closing it must not leave the reader with nowhere to look, so the cards
    the page already had keep being written.
    """
    app = (FRONTEND / "js" / "app.js").read_text(encoding="utf-8")
    panel = app.split("function setStatusPanel(", 1)[1].split("\n  }", 1)[0]
    assert "status-text" in panel and "renderStages(stage)" in panel

    alignment = (FRONTEND / "js" / "alignment.js").read_text(encoding="utf-8")
    progress = alignment.split("function setProgress(", 1)[1].split("\n  }", 1)[0]
    assert "alignment-progress-text" in progress


# ---------------------------------------------------------------------------
# 3. The Overview's two columns, and the episode playing in one of them
# ---------------------------------------------------------------------------


def test_the_video_id_is_checked_before_it_reaches_an_iframe_src():
    """It is interpolated into a URL, so encoding it is not enough.

    Anything that is not YouTube's own 11-character id must render nothing
    rather than be escaped and sent, which is the one rule here that is about
    safety rather than about layout.
    """
    source = (FRONTEND / "js" / "dashboard.js").read_text(encoding="utf-8")
    body = source.split("function renderHeroPlayer(", 1)[1].split("\n  }", 1)[0]
    assert "/^[A-Za-z0-9_-]{11}$/.test(videoId)" in body, (
        "the id must be matched against YouTube's shape before it is used"
    )
    # The guard has to come before the src is built, or it guards nothing.
    assert body.index(".test(videoId)") < body.index("frame.src")


def test_the_episode_does_not_start_talking_on_arrival():
    """This page is opened to read the analysis."""
    source = (FRONTEND / "js" / "dashboard.js").read_text(encoding="utf-8")
    body = source.split("function renderHeroPlayer(", 1)[1].split("\n  }", 1)[0]
    assert "autoplay" not in body


def test_the_player_is_not_rebuilt_under_a_reader_who_is_watching():
    """A dashboard re-render must not restart the episode from zero."""
    source = (FRONTEND / "js" / "dashboard.js").read_text(encoding="utf-8")
    body = source.split("function renderHeroPlayer(", 1)[1].split("\n  }", 1)[0]
    assert "if (playerVideoId === videoId) return;" in body


def test_the_hero_is_the_stats_and_the_episode_side_by_side():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    grid = html.split('<div class="hero-grid">', 1)[1].split("<!-- The signature", 1)[0]
    assert 'class="hero-stats"' in grid and 'class="hero-side"' in grid
    # Stats first in source order, so the reading order matches the columns.
    assert grid.index("hero-stats") < grid.index("hero-side")
    # The quote belongs to the episode it is about, under the player.
    side = grid.split('class="hero-side"', 1)[1]
    assert 'id="hero-player"' in side and 'id="hero-bubble"' in side
    assert side.index('id="hero-player"') < side.index('id="hero-bubble"')


def test_the_wave_spans_both_columns():
    """It is a timeline of the whole episode and reads badly in half a column."""
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    hero = html.split('<section class="hero"', 1)[1].split("</section>", 1)[0]
    grid = hero.split('<div class="hero-grid">', 1)[1]
    # The wave is a sibling of the grid, not inside a column of it.
    assert 'id="wave"' in hero
    assert 'id="wave"' not in grid.split("</div>\n        </div>", 1)[0]


def test_the_channel_is_not_named_twice_on_the_same_screen():
    """The bar above the hero already carries it, under the title."""
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert 'id="episode-channel"' in html, "the bar is where the channel is named"
    assert "hero-channel" not in html, "the hero repeated it a few pixels lower"
    # Removed, not merely left unwritten.
    for path in (FRONTEND / "js" / "dashboard.js", FRONTEND / "css" / "styles.css"):
        assert "hero-channel" not in path.read_text(encoding="utf-8"), path.name


# ---------------------------------------------------------------------------
# 4. The account menu
# ---------------------------------------------------------------------------


def test_every_class_the_account_menu_writes_is_one_the_stylesheet_defines():
    """The menu built its name and email with class names styled nowhere.

    They were therefore bare inline spans, and an email address -- one
    unbroken word, routinely longer than the menu is wide -- pushed the menu
    off the right of the window. The specific pair is fixed; this catches the
    next one, because a class that exists only in the script looks perfectly
    correct in review.
    """
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    written = set()
    for name in ("auth.js", "discovery.js"):
        source = (FRONTEND / "js" / name).read_text(encoding="utf-8")
        written |= set(re.findall(r'className = "(auth-[\w-]+)"', source))

    assert written, "no account-menu classes found; has the markup moved?"
    missing = sorted(c for c in written if f".{c}" not in css)
    assert not missing, f"written by script but styled nowhere: {missing}"


def test_a_long_address_cannot_widen_the_menu_off_the_screen():
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    menu = css.split(".account-menu {", 1)[1].split("}", 1)[0]
    assert "max-width" in menu, "the menu grows to fit the longest email without one"
    email = css.split(".auth-header-email {", 1)[1].split("}", 1)[0]
    assert "overflow-wrap: anywhere" in email, (
        "an address has no spaces to wrap at, so it needs to break anywhere"
    )


# ---------------------------------------------------------------------------
# 5. The merged top bar
# ---------------------------------------------------------------------------


def test_the_bar_carries_the_four_tabs_and_nothing_of_the_episode():
    """The bar is for navigating; the episode names itself on the page.

    The title in the bar had to be cut mid-word to fit beside the tabs, and
    the channel under it was repeated by the hero a few pixels lower. Both
    moved down to the first row of the page, which has the width for them.
    """
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    header = html.split('<header class="site-header"', 1)[1].split("</header>", 1)[0]
    assert 'id="episode-tabs"' in header, "the four pages belong in the bar"
    for element_id in ("episode-back-btn", "episode-identity", "episode-thumb"):
        assert element_id not in header, f"{element_id} is still crowding the bar"

    main = html.split('<main class="container" id="main-content">', 1)[1]
    for element_id in ("episode-bar", "episode-back-btn", "episode-title"):
        assert element_id in main, f"{element_id} did not land on the page"


def test_the_episode_row_serves_all_four_pages_not_just_the_overview():
    """Timeline, Comments and Report need the same way back and the same title.

    Only the Overview has a hero, so putting the row inside it would have left
    the other three with no title and no way back to the list.
    """
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    main = html.split('<main class="container" id="main-content">', 1)[1]
    bar_at = main.index('id="episode-bar"')
    first_view_at = main.index('<section id="view-target"')
    assert bar_at < first_view_at, "the row must sit above the views, not inside one"


def test_the_episode_and_the_product_tabs_never_share_the_column():
    """Both want the middle of the bar, so one has to stand down."""
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    assert "body.is-episode-open .workspace-nav-bar" in css
    app = (FRONTEND / "js" / "app.js").read_text(encoding="utf-8")
    visibility = app.split("function applyEpisodeBarVisibility(", 1)[1].split("\n  }", 1)[0]
    assert 'classList.toggle("is-episode-open"' in visibility, (
        "the class must follow the bar's own visibility, not be set separately"
    )


def test_the_two_tab_groups_swap_without_resizing_the_bar():
    """Both groups are four fixed labels, so the bar's own columns hold.

    While an episode is open the product tabs stand down and the episode's
    four pages take the middle column. Because they are the same kind of
    object, no per-state grid override is needed on the desktop layout, and
    nothing in the bar moves as you go in and out of an episode.
    """
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    base = css.split(".site-header .header-inner {", 1)[1].split("}", 1)[0]
    assert "grid-template-columns: 1fr auto 1fr" in base

    # The desktop layout must not be re-templated per state; only the phone
    # breakpoint may, and it does so to let the tab group scroll.
    overrides = [
        line
        for line in css.splitlines()
        if "is-episode-open" in line and "header-inner" in line
    ]
    for line in overrides:
        assert line.startswith("  "), (
            "a desktop-level header-inner override is back; the swap should need none"
        )


def test_the_chrome_is_one_bar_tall_now():
    """--chrome-height is what a programmatic scroll clears; it must not lie."""
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    root = css.split(":root {", 1)[1].split("\n}", 1)[0]
    header = [l for l in root.splitlines() if "--header-height:" in l][0].split(":")[1]
    chrome = [l for l in root.splitlines() if "--chrome-height:" in l][0].split(":")[1]
    assert header.strip() == chrome.strip(), (
        "with one bar, the chrome to clear is exactly that bar"
    )
    # The tokens the second strip needed are gone rather than left dangling.
    assert "--episode-bar-h" not in css and "--episode-gap" not in css


def test_the_overview_headline_is_not_a_landing_page_size():
    """48px filled the window with the verdict and pushed the wave below it."""
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    headline = css.split(".hero-headline {", 1)[1].split("}", 1)[0]
    assert "var(--text-3xl)" not in headline, "the hero headline is still 48px"
    assert "var(--text-2xl)" in headline


def test_the_quote_card_holds_still():
    """A card that drifts is hard to read, and it was the tallest thing here."""
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    bubble = css.split(".hero-bubble {", 1)[1].split("}", 1)[0]
    assert "animation" not in bubble
    # Removed, not merely unreferenced.
    assert "podlens-float" not in css


def test_the_alignment_steps_are_the_orchestrators_own_order():
    """A step list that drifts from the backend would highlight nothing."""
    service = (
        ROOT / "app" / "services" / "alignment_orchestration_service.py"
    ).read_text(encoding="utf-8")
    block = service.split("class AlignmentExecutionStage(", 1)[1].split("class ", 1)[0]
    backend_order = [
        line.split('"')[1]
        for line in block.splitlines()
        if '= "' in line and "COMPLETED" not in line and "CANCELLED" not in line
        and "FAILED" not in line
    ]

    alignment = (FRONTEND / "js" / "alignment.js").read_text(encoding="utf-8")
    listed = alignment.split("const STAGE_SEQUENCE = [", 1)[1].split("];", 1)[0]
    frontend_order = [line.split('"')[1] for line in listed.splitlines() if '["' in line]

    assert frontend_order == backend_order, (
        "the popup's steps must be the stages the orchestrator actually runs, in order"
    )
