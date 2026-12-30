// Renders the executive audience intelligence briefing report
const PodLensReport = (() => {
  async function load(analysisId) {
    const container = document.getElementById("report-content");
    if (!container) return;
    container.innerHTML = '<p class="text-dim" style="padding: 2rem 0; text-align: center;">Generating executive audience intelligence report…</p>';

    try {
      const data = await PodLensApi.getReport(analysisId);
      render(data);
    } catch (err) {
      container.innerHTML = `<p class="text-dim" style="padding: 2rem 0; text-align: center;">Failed to load report: ${PodLensDashboard.escapeHtml(err.message)}</p>`;
    }
  }

  const DATE_FORMAT = { day: "numeric", month: "long", year: "numeric" };

  function formatReportDate(value) {
    const when = value ? new Date(value) : new Date();
    if (isNaN(when.getTime())) return "";
    return when.toLocaleDateString("en-GB", DATE_FORMAT);
  }

  function render(data) {
    const container = document.getElementById("report-content");
    if (!container) return;
    const esc = PodLensDashboard.escapeHtml;
    const likes = (n) => `${n} ${n === 1 ? "like" : "likes"}`;

    // The ordinary processing notice belongs with the small print at the end
    // of the report, word for word. Only a failed or partial run still stops
    // the reader at the top of the page, outside the printed document.
    const noticeText = data.warnings && data.warnings.length ? data.warnings.join(" ") : "";

    const partialNotice = data.is_partial
      ? `<div class="report-alert-banner report-alert-info">
          <strong>ℹ Incomplete Pipeline:</strong> Analysis finished with status "${esc(data.status)}". Some sections may be preliminary.
        </div>`
      : "";

    // Sentiment Calculations (guarantees no "undefined%" ever)
    const pos = (data.sentiment && typeof data.sentiment.positive === "number") ? data.sentiment.positive : 0;
    const neg = (data.sentiment && typeof data.sentiment.negative === "number") ? data.sentiment.negative : 0;
    const neu = (data.sentiment && typeof data.sentiment.neutral === "number") ? data.sentiment.neutral : 0;
    const sTotal = (data.sentiment && data.sentiment.total_analyzed)
      ? data.sentiment.total_analyzed
      : ((pos + neg + neu) || (data.total_comments_analyzed || 1));

    const posPct = ((pos / sTotal) * 100).toFixed(1);
    const negPct = ((neg / sTotal) * 100).toFixed(1);
    const neuPct = ((neu / sTotal) * 100).toFixed(1);
    const avgScore = sTotal > 0 ? ((pos * 1.0 + neu * 0.5) / sTotal).toFixed(3) : "0.000";

    // Clean author names (prevents the "@@" double-at bug). The comment is
    // printed whole and unquoted: a PDF has no "See more" button, and YouTube
    // text very often carries quotation marks of its own.
    const topComments = (data.important_comments || [])
      .map((c) => {
        const rawAuthor = c.author_display_name
          ? c.author_display_name.trim().replace(/^@+/, "")
          : "audience_member";
        const badgeClass = PodLensDashboard.sentimentBadgeClass(c.sentiment_label);
        const label = c.sentiment_label ? String(c.sentiment_label) : "";
        const badgeLabel = label ? label.charAt(0).toUpperCase() + label.slice(1) : "Not scored";
        return `
              <div class="report-comment-card">
                <p class="report-comment-quote" dir="auto">${esc(c.original_text)}</p>
                <div class="report-comment-footer">
                  <strong class="report-comment-author">@${esc(rawAuthor)}</strong>
                  <span class="report-comment-meta">${likes(Number(c.like_count) || 0)}</span>
                  <span class="report-badge report-badge-${badgeClass.replace("badge-", "")}">${esc(badgeLabel)}</span>
                </div>
              </div>`;
      })
      .join("");

    const themes = (data.insights && data.insights.discussion_themes) || [];
    const themesHtml = themes.length
      ? `<div class="report-themes-wrap">${themes
          .map((t) => `<span class="report-theme-pill">${esc(t)}</span>`)
          .join("")}</div>`
      : "";

    const futureTopics =
      data.insights && data.insights.future_topics ? data.insights.future_topics.slice(0, 5) : [];
    const topicsHtml = futureTopics.length
      ? `<ol class="report-topics-grid">${futureTopics
          .map(
            (t, i) => `
              <li class="report-topic-row">
                <b class="report-topic-idx">${i + 1}</b>
                <span class="report-topic-text">${esc(t)}</span>
              </li>`
          )
          .join("")}</ol>`
      : "";

    // The server's own sentence when the summary could not be written; no
    // invented stand-in when there is neither a summary nor a reason.
    const summaryText =
      data.insights && data.insights.status === "available" && data.insights.audience_summary
        ? data.insights.audience_summary
        : (data.insights && data.insights.error) || "";

    // "24 December 2026" -- the same wording on screen, in the PDF and in
    // print, rather than the browser's short numeric locale string.
    const generatedDateStr = formatReportDate(data.generated_at);

    // A section with nothing real in it is left out rather than filled with a
    // sentence saying it is empty.
    const section = (title, body) =>
      body ? `<section class="report-section"><h3>${title}</h3>${body}</section>` : "";

    const sentimentHtml = sTotal
      ? `
            <div class="report-bar" aria-hidden="true">
              <i class="report-bar-fill report-fill-positive" style="flex: ${pos};"></i>
              <i class="report-bar-fill report-fill-neutral" style="flex: ${neu};"></i>
              <i class="report-bar-fill report-fill-negative" style="flex: ${neg};"></i>
            </div>
            <div class="report-bar-key">
              <span><i class="report-key-dot report-fill-positive"></i>Positive ${pos} (${posPct}%)</span>
              <span><i class="report-key-dot report-fill-neutral"></i>Neutral ${neu} (${neuPct}%)</span>
              <span><i class="report-key-dot report-fill-negative"></i>Negative ${neg} (${negPct}%)</span>
            </div>
            <p class="report-sentiment-note">Average sentiment score ${avgScore}, on a scale of 0.0 to 1.0.</p>`
      : "";

    const aboutRows = [
      ["Status", data.status ? String(data.status).replace(/_/g, " ") : ""],
      [
        "Views",
        typeof data.video.view_count === "number" ? data.video.view_count.toLocaleString() : "",
      ],
      ["Video ID", data.video.video_id || ""],
    ].filter((row) => row[1] !== "" && row[1] != null);

    const aboutHtml = `
            <b>About this data</b>
            ${noticeText ? `<p class="report-note-line">${esc(noticeText)}</p>` : ""}
            <dl class="report-note-facts">
              ${aboutRows
                .map((row) => `<div><dt>${row[0]}</dt><dd>${esc(String(row[1]))}</dd></div>`)
                .join("")}
            </dl>`;

    container.innerHTML = `
      ${partialNotice}
      <article class="report-doc">
        <div class="report-cover">
          <div class="report-cover-k">
            <span>PodLens audience report</span>
            <span>${esc(generatedDateStr)}</span>
          </div>
          <h2 class="report-video-title">${esc(data.video.title || "(Title Unavailable)")}</h2>
          <p class="report-cover-channel">${esc(data.video.channel_title || "Unknown channel")}</p>
        </div>

        <div class="report-in">
          <div class="report-kpi-grid">
            <div class="report-kpi-card report-kpi-a">
              <span class="report-kpi-val">${data.total_comments_collected}</span>
              <span class="report-kpi-label">comments read</span>
            </div>
            <div class="report-kpi-card report-kpi-b">
              <span class="report-kpi-val">${sTotal ? `${posPct}%` : "—"}</span>
              <span class="report-kpi-label">positive</span>
            </div>
            <div class="report-kpi-card report-kpi-c">
              <span class="report-kpi-val">${data.spam_count}</span>
              <span class="report-kpi-label">spam removed</span>
              <span class="report-kpi-note">${data.spam_percentage}% of all comments</span>
            </div>
            <div class="report-kpi-card report-kpi-d">
              <span class="report-kpi-val">${data.total_comments_analyzed}</span>
              <span class="report-kpi-label">comments scored</span>
              <span class="report-kpi-note">${data.other_language_count || 0} in another language</span>
            </div>
          </div>

          ${section("How listeners felt", sentimentHtml)}
          ${section(
            "In short",
            summaryText ? `<p class="report-summary-text">${esc(summaryText)}</p>` : ""
          )}
          ${section("What they talked about", themesHtml)}
          ${section("Ideas for the next episode", topicsHtml)}
          ${section(
            "Top comments",
            topComments ? `<div class="report-comments-wrap">${topComments}</div>` : ""
          )}

          <section class="report-note">${aboutHtml}</section>

          <div class="report-document-footer">
            Made with PodLens, analysis #${data.analysis_id}
          </div>
        </div>
      </article>
    `;

    // Wire up direct PDF download button
    const downloadBtn = document.getElementById("download-pdf-btn");
    if (downloadBtn) {
      downloadBtn.onclick = downloadPdf;
    }
  }

  // --- html2pdf, loaded on demand ------------------------------------------

  const HTML2PDF_SOURCES = [
    "https://cdn.jsdelivr.net/npm/html2pdf.js@0.10.1/dist/html2pdf.bundle.min.js",
    "https://cdnjs.cloudflare.com/ajax/libs/html2pdf.js/0.10.1/html2pdf.bundle.min.js",
  ];

  let html2pdfLoad = null;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const tag = document.createElement("script");
      tag.src = src;
      tag.onload = resolve;
      tag.onerror = () => reject(new Error(`could not be fetched from ${src}`));
      document.head.appendChild(tag);
    });
  }

  /**
   * Fetch the PDF library once, on the first export. Mirrors are tried in order.
   * The promise is memoised only on success, so a failed attempt (offline, CDN
   * blocked) can be retried by pressing the button again.
   */
  function loadHtml2Pdf() {
    if (typeof html2pdf !== "undefined") return Promise.resolve();
    if (html2pdfLoad) return html2pdfLoad;
    html2pdfLoad = (async () => {
      let lastError = null;
      for (const src of HTML2PDF_SOURCES) {
        try {
          await loadScript(src);
          if (typeof html2pdf !== "undefined") return;
          lastError = new Error(`loaded ${src} but it defined no html2pdf`);
        } catch (err) {
          lastError = err;
        }
      }
      throw new Error(
        "The PDF export library could not be loaded, so the report cannot be " +
          "saved as a PDF. This usually means no internet connection or a blocked " +
          "CDN. Your browser's own Print to PDF is opening instead. " +
          `(${lastError ? lastError.message : "unknown error"})`
      );
    })();
    try {
      return html2pdfLoad;
    } finally {
      // Not memoised across failures: the next click should try again.
      html2pdfLoad.catch(() => {
        html2pdfLoad = null;
      });
    }
  }

  // --- Real A4 pagination -----------------------------------------------
  //
  // The old export handed the whole report to html2pdf, which rasterises it
  // into one very tall canvas and then slices that image at fixed A4
  // intervals. Its avoid-everything page-break mode only moved where the cuts
  // landed, so one still fell through a row of theme pills, through a comment, and
  // one pixel into the top of a card; the slack it left behind showed up as a
  // gap and a blank final page.
  //
  // So the picture is no longer sliced at all. The off-screen copy is laid
  // out as real A4 page elements of a fixed size, each block is measured
  // after the fonts have loaded and placed on the page it actually fits on,
  // and every page is rasterised on its own and added to the PDF as one page.

  const PAGE_W = 794; // 210mm at 96dpi
  const PAGE_H = 1123; // 297mm at 96dpi
  const PAGE_MARGIN = 40;
  const FOOT_SPACE = 34;

  /** The bottom of the last child, against the page body's content box. */
  function overflows(body) {
    const last = body.lastElementChild;
    if (!last) return false;
    const padBottom = parseFloat(getComputedStyle(body).paddingBottom) || 0;
    return last.getBoundingClientRect().bottom > body.getBoundingClientRect().bottom - padBottom + 0.5;
  }

  function emptyCloneOf(el) {
    const copy = el.cloneNode(false);
    while (copy.firstChild) copy.removeChild(copy.firstChild);
    return copy;
  }

  /**
   * Cut one over-long comment between two lines of text.
   *
   * Only ever reached by a single comment taller than a whole page. The words
   * are split, never characters, so nothing is dropped and nothing is
   * duplicated: part one holds the first `k` words and no footer, and the
   * remainder carries the rest of the words and the footer.
   */
  function splitComment(card, host, body) {
    const quote = card.querySelector(".report-comment-quote");
    if (!quote) return null;
    const words = quote.textContent.split(/\s+/).filter(Boolean);
    if (words.length < 2) return null;

    const footer = card.querySelector(".report-comment-footer");
    if (footer) footer.remove();

    let low = 1;
    let high = words.length - 1;
    let best = 1;
    while (low <= high) {
      const mid = Math.floor((low + high) / 2);
      quote.textContent = words.slice(0, mid).join(" ");
      if (overflows(body)) {
        high = mid - 1;
      } else {
        best = mid;
        low = mid + 1;
      }
    }
    quote.textContent = words.slice(0, best).join(" ");

    const rest = card.cloneNode(true);
    const restQuote = rest.querySelector(".report-comment-quote");
    restQuote.textContent = words.slice(best).join(" ");
    if (footer) rest.appendChild(footer);
    return rest;
  }

  /**
   * Lay the report out as A4 pages.
   *
   * Returns the off-screen wrapper (already in the document, because nothing
   * can be measured or rasterised while it is display:none) and its pages.
   */
  function buildPages(reportDoc) {
    const source = reportDoc.cloneNode(true);
    const cover = source.querySelector(".report-cover");
    const inner = source.querySelector(".report-in");

    const wrapper = document.createElement("div");
    wrapper.id = "podlens-pdf-export-wrapper";
    // Off to the side rather than hidden: nothing can be measured or
    // rasterised while it is display:none, but it must not flash up on the
    // page either while the export is running.
    wrapper.style.cssText = "position:absolute;top:0;left:-10000px;width:794px;margin:0;padding:0;background:#FFFFFF;";

    const sheet = document.createElement("div");
    sheet.className = "pdf-pages";
    wrapper.appendChild(sheet);
    document.body.appendChild(wrapper);

    // A spare sheet, never exported, used only to measure a comment card at
    // the width of one column before deciding where it goes.
    const probe = document.createElement("div");
    probe.className = "pdf-page report-doc pdf-export-mode";
    probe.style.cssText = "position:absolute;top:0;left:0;visibility:hidden;";
    const probeBody = document.createElement("div");
    probeBody.className = "pdf-page-body";
    probe.appendChild(probeBody);
    wrapper.appendChild(probe);

    /** Mark every comment longer than about eight lines at half width. */
    function markLongComments(items, gridShell) {
      const host = gridShell.cloneNode(false);
      probeBody.appendChild(host);
      items.forEach((item) => {
        const test = item.cloneNode(true);
        host.appendChild(test);
        const quote = test.querySelector(".report-comment-quote");
        if (quote) {
          const line = parseFloat(getComputedStyle(quote).lineHeight) || 22;
          if (quote.getBoundingClientRect().height > line * 8 + 1) {
            item.classList.add("report-comment-wide");
          }
        }
        test.remove();
      });
      host.remove();
    }

    /** No card is left alone in a half-width row, which would leave a hole. */
    function tidyRows(host) {
      const kids = Array.from(host.children);
      for (let i = 0; i < kids.length; i += 1) {
        if (kids[i].classList.contains("report-comment-wide")) continue;
        const next = kids[i + 1];
        if (next && !next.classList.contains("report-comment-wide")) {
          i += 1;
          continue;
        }
        kids[i].classList.add("report-comment-wide");
      }
    }

    const pages = [];

    function newPage(withCover) {
      const page = document.createElement("div");
      // Every page carries the paper's own classes, not just the container
      // around them: the library renders a page by cloning it into a
      // container of its own, where any ancestor is gone, and with it every
      // ".report-doc ..." rule -- which is where the paper's light palette,
      // its yellow theme pills and its tinted idea rows all live.
      page.className = "pdf-page report-doc pdf-export-mode";
      let used = 0;
      if (withCover && cover) {
        page.appendChild(cover);
        used = cover.getBoundingClientRect().height;
      }
      const body = document.createElement("div");
      body.className = "pdf-page-body";
      if (withCover && cover) body.classList.add("pdf-page-body-after-cover");
      page.appendChild(body);

      const foot = document.createElement("div");
      foot.className = "pdf-page-foot";
      page.appendChild(foot);

      sheet.appendChild(page);
      // Measured only after the cover is in the document, so its real height
      // (which depends on how many lines the title wrapped to) is known.
      const coverH = withCover && cover ? cover.getBoundingClientRect().height : 0;
      body.style.height = `${PAGE_H - coverH - FOOT_SPACE}px`;
      pages.push(page);
      return body;
    }

    let body = newPage(true);

    /** Put one atomic block on the current page, or on a fresh one. */
    function placeBlock(block) {
      body.appendChild(block);
      if (overflows(body) && body.children.length > 1) {
        block.remove();
        body = newPage(false);
        body.appendChild(block);
      }
    }

    Array.from(inner.children).forEach((child) => {
      const isSection = child.classList.contains("report-section");
      if (!isSection) {
        // The figures, the "About this data" box and the footer line are each
        // one thing that is never broken up.
        placeBlock(child);
        return;
      }

      const heading = child.querySelector("h3");
      const grid =
        child.querySelector(".report-topics-grid") || child.querySelector(".report-comments-wrap");

      if (!grid) {
        // A section whose body is one block: the sentiment bar with its key,
        // the summary, the row of theme pills.
        placeBlock(child);
        return;
      }

      const items = Array.from(grid.children);
      const sectionShell = emptyCloneOf(child);
      const gridShell = emptyCloneOf(grid);
      const isComments = grid.classList.contains("report-comments-wrap");
      const hosts = [];
      if (isComments) markLongComments(items, gridShell);

      let section = sectionShell.cloneNode(false);
      if (heading) section.appendChild(heading.cloneNode(true));
      let host = gridShell.cloneNode(false);
      hosts.push(host);
      section.appendChild(host);
      body.appendChild(section);

      items.forEach((item, index) => {
        host.appendChild(item);
        if (!overflows(body)) return;

        item.remove();

        if (index === 0 && body.children.length > 1) {
          // The heading would be left alone at the foot of the page: move the
          // whole section, heading and first item together, to the next page.
          section.remove();
          body = newPage(false);
          section = sectionShell.cloneNode(false);
          if (heading) section.appendChild(heading.cloneNode(true));
          host = gridShell.cloneNode(false);
          hosts.push(host);
          section.appendChild(host);
          body.appendChild(section);
          host.appendChild(item);
          if (!overflows(body)) return;
          item.remove();
        }

        if (host.children.length === 0) {
          // Nothing else is on this page and it still does not fit, so this is
          // the one case that may be cut: a single very long comment.
          host.appendChild(item);
          let rest = overflows(body) ? splitComment(item, host, body) : null;
          while (rest) {
            body = newPage(false);
            section = sectionShell.cloneNode(false);
            host = gridShell.cloneNode(false);
            hosts.push(host);
            section.appendChild(host);
            body.appendChild(section);
            host.appendChild(rest);
            rest = overflows(body) ? splitComment(rest, host, body) : null;
          }
          return;
        }

        // The section carries on over the page, without repeating its heading.
        body = newPage(false);
        section = sectionShell.cloneNode(false);
        host = gridShell.cloneNode(false);
        hosts.push(host);
        section.appendChild(host);
        body.appendChild(section);
        host.appendChild(item);
      });

      if (!host.children.length) section.remove();
      if (isComments) hosts.forEach(tidyRows);
    });

    probe.remove();

    pages.forEach((page, i) => {
      const foot = page.querySelector(".pdf-page-foot");
      if (foot) foot.textContent = `Page ${i + 1} of ${pages.length}`;
    });

    return { wrapper, pages };
  }

  /**
   * An empty A4 jsPDF document, from the library that is already loaded.
   *
   * The bundle keeps html2canvas and jsPDF to itself and exports only
   * html2pdf, and the class it holds cannot be constructed from outside. So
   * the document is started the one way the bundle allows -- on a throwaway
   * 10px box -- and that first sheet is deleted once this file's own pages
   * have been added. Nothing else of the library's paging is used, which is
   * the whole point: the breaks are decided here, not by slicing a picture.
   */
  async function blankPdf() {
    const tiny = document.createElement("div");
    tiny.style.cssText = "position:absolute;left:-10000px;top:0;width:10px;height:10px;background:#fff";
    document.body.appendChild(tiny);
    try {
      return await html2pdf()
        .set({
          jsPDF: { unit: "mm", format: "a4", orientation: "portrait", compress: true },
          html2canvas: { scale: 1, logging: false, backgroundColor: "#FFFFFF" },
        })
        .from(tiny)
        .toPdf()
        .get("pdf");
    } finally {
      tiny.remove();
    }
  }

  /** One canvas of exactly one A4 page, drawn by the bundle's html2canvas. */
  function pageCanvas(page) {
    return html2pdf()
      .set({
        // No width, height or scroll offsets: the library puts the page in
        // its own container and works those out itself, and overriding them
        // moved the captured area sideways and cut the left of the page off.
        html2canvas: { scale: 2, useCORS: true, logging: false, backgroundColor: "#FFFFFF" },
      })
      .from(page)
      .toCanvas()
      .get("canvas");
  }

  async function downloadPdf() {
    const reportDoc = document.querySelector(".report-doc");
    if (!reportDoc) return;

    const downloadBtn = document.getElementById("download-pdf-btn");
    const origHtml = downloadBtn ? downloadBtn.innerHTML : "";
    if (downloadBtn) {
      downloadBtn.disabled = true;
      downloadBtn.innerHTML = `<span>⏳</span> <span>Generating PDF…</span>`;
    }

    let wrapper = null;
    const prevScrollX = window.scrollX;
    const prevScrollY = window.scrollY;

    try {
      // The 0.3 MB html2pdf bundle is fetched on the first export, not in the
      // page head: every page load used to pay for it, and most sessions never
      // export a report at all.
      await loadHtml2Pdf();

      const pdf = await blankPdf();
      if (!pdf || typeof pdf.addImage !== "function") {
        throw new Error("the PDF library loaded but gave no usable document");
      }

      const titleEl = document.querySelector(".report-video-title");
      const rawTitle = titleEl ? titleEl.textContent.trim() : "Briefing";
      const cleanTitle = rawTitle.replace(/[^a-zA-Z0-9_-]/g, "_").replace(/_+/g, "_").slice(0, 50);
      const filename = `PodLens_Report_${cleanTitle || "Audit"}.pdf`;

      // Nothing is measured until the display faces are actually in use: with
      // a fallback font still on screen every height is wrong, and the blocks
      // would be assigned to the wrong pages.
      if (document.fonts && document.fonts.ready) await document.fonts.ready;

      window.scrollTo(0, 0);

      const built = buildPages(reportDoc);
      wrapper = built.wrapper;

      for (let i = 0; i < built.pages.length; i += 1) {
        // One canvas per page, at exactly the page box, so the image maps on
        // to the A4 sheet one to one and nothing is scaled or cropped.
        const canvas = await pageCanvas(built.pages[i]);
        pdf.addPage();
        pdf.addImage(canvas.toDataURL("image/jpeg", 0.95), "JPEG", 0, 0, 210, 297);
      }

      // The throwaway sheet the document had to be started on. Dropping it
      // last is also what guarantees there is no blank page at either end.
      pdf.deletePage(1);

      pdf.save(filename);
    } catch (err) {
      console.warn("Direct PDF generation error, falling back to window.print():", err);
      // Say what went wrong rather than silently opening the print dialog.
      const note = document.getElementById("report-export-error");
      if (note) {
        note.textContent = err && err.message ? err.message : String(err);
        note.hidden = false;
      }
      window.print();
    } finally {
      if (wrapper && wrapper.parentNode) {
        wrapper.parentNode.removeChild(wrapper);
      }
      window.scrollTo(prevScrollX, prevScrollY);
      if (downloadBtn) {
        downloadBtn.disabled = false;
        downloadBtn.innerHTML = origHtml;
      }
    }
  }

  return { load, downloadPdf };
})();
