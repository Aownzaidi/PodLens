// Light/dark theme.
//
// Light is the default for a new visitor, whatever their OS is set to: that is
// the product decision, and it is why css/styles.css has no
// prefers-color-scheme block in its token layer any more. Dark is a choice,
// expressed as data-theme="dark" on <html> and remembered in localStorage.
//
// Loaded in <head>, before <body> is parsed, so a returning user who chose dark
// gets it before the first paint rather than seeing a light flash first.
const PodLensTheme = (() => {
  "use strict";

  const STORAGE_KEY = "podlens-theme";
  const root = document.documentElement;

  // Storage is wrapped because it throws, not returns, in private-browsing modes
  // and whenever a browser blocks site data. A theme toggle must never be the
  // thing that breaks the page.
  function readStored() {
    try {
      const value = window.localStorage.getItem(STORAGE_KEY);
      return value === "light" || value === "dark" ? value : null;
    } catch (_) {
      return null;
    }
  }

  function writeStored(value) {
    try {
      window.localStorage.setItem(STORAGE_KEY, value);
    } catch (_) {
      // Remembering is a convenience; the theme still applies for this page.
    }
  }

  /**
   * The theme actually in effect.
   *
   * A stored choice, or light. The OS preference is deliberately not consulted:
   * it used to be the default here, which meant a first-time visitor on a dark
   * desktop met a dark product. Light is the product's own default now.
   */
  function current() {
    return readStored() === "dark" ? "dark" : "light";
  }

  function apply(theme) {
    if (theme === "light" || theme === "dark") {
      root.setAttribute("data-theme", theme);
    } else {
      root.removeAttribute("data-theme");
    }
  }

  // --- Toggle button -------------------------------------------------------

  const SVG_NS = "http://www.w3.org/2000/svg";

  // Each icon is a list of [tagName, attributes]. Built with createElementNS
  // rather than innerHTML, so this module uses no HTML sink at all.
  const SUN = [
    ["circle", { cx: 12, cy: 12, r: 4 }],
    ["line", { x1: 12, y1: 2, x2: 12, y2: 4 }],
    ["line", { x1: 12, y1: 20, x2: 12, y2: 22 }],
    ["line", { x1: 4.2, y1: 4.2, x2: 5.6, y2: 5.6 }],
    ["line", { x1: 18.4, y1: 18.4, x2: 19.8, y2: 19.8 }],
    ["line", { x1: 2, y1: 12, x2: 4, y2: 12 }],
    ["line", { x1: 20, y1: 12, x2: 22, y2: 12 }],
    ["line", { x1: 4.2, y1: 19.8, x2: 5.6, y2: 18.4 }],
    ["line", { x1: 18.4, y1: 5.6, x2: 19.8, y2: 4.2 }],
  ];

  const MOON = [["path", { d: "M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" }]];

  function buildIcon(theme) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");

    (theme === "dark" ? SUN : MOON).forEach(([tag, attrs]) => {
      const node = document.createElementNS(SVG_NS, tag);
      Object.keys(attrs).forEach((key) => node.setAttribute(key, String(attrs[key])));
      svg.appendChild(node);
    });
    return svg;
  }

  function renderButton(button, theme) {
    const next = theme === "dark" ? "light" : "dark";

    while (button.firstChild) button.removeChild(button.firstChild);
    button.appendChild(buildIcon(theme));

    const label = document.createElement("span");
    label.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    button.appendChild(label);

    button.setAttribute("aria-label", `Switch to ${next} mode`);
    button.setAttribute("title", `Switch to ${next} mode`);
  }

  function initToggle() {
    const button = document.getElementById("theme-toggle");
    if (!button) return;

    renderButton(button, current());

    button.addEventListener("click", () => {
      const next = current() === "dark" ? "light" : "dark";
      apply(next);
      writeStored(next);
      renderButton(button, next);
    });
  }

  // Apply the stored choice immediately, at parse time. Nothing is written for
  // light: the absence of the attribute IS light, so a user who has never
  // touched the switch has no stored value and gets the default.
  apply(readStored());

  if (typeof document !== "undefined" && document.addEventListener) {
    document.addEventListener("DOMContentLoaded", initToggle);
  }

  return { current, apply, initToggle };
})();
