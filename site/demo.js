"use strict";

const routes = document.querySelectorAll("[data-persona]");
const radios = document.querySelectorAll('input[name="persona"]');

function syncRoutes() {
  const selected = document.querySelector('input[name="persona"]:checked').value;
  for (const route of routes) {
    if (route.dataset.persona === selected) route.setAttribute("aria-current", "true");
    else route.removeAttribute("aria-current");
  }
}

for (const route of routes) {
  route.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    const radio = document.getElementById("persona-" + route.dataset.persona);
    radio.checked = true;
    syncRoutes();
    // Keep the link's native fragment navigation and move keyboard focus with it.
    requestAnimationFrame(() => radio.focus({ preventScroll: true }));
  });
}
for (const radio of radios) radio.addEventListener("change", syncRoutes);
syncRoutes();

const labels = {
  checking: "Checking availability…",
  available: "Available now",
  busy: "Busy · Try again shortly",
  daily_limit: "Daily limit reached",
  unknown: "Status unavailable",
};

function showAvailability(state) {
  const safeState = typeof state === "string" && Object.hasOwn(labels, state) ? state : "unknown";
  for (const el of document.querySelectorAll(".availability")) {
    el.dataset.state = safeState;
    if (el.textContent !== labels[safeState]) el.textContent = labels[safeState];
  }
}

function count(value) {
  return Number.isSafeInteger(value) && value >= 0;
}

function showMetrics(metrics) {
  const valid = metrics && count(metrics.completed) && count(metrics.sample_size)
    && metrics.sample_size <= metrics.completed && count(metrics.minimum_samples)
    && metrics.minimum_samples >= 5;
  const enough = valid && metrics.sample_size >= metrics.minimum_samples;
  const measured = enough && count(metrics.median_first_audio_ms) && count(metrics.playback_clears);
  document.getElementById("completed").textContent = valid ? metrics.completed : "—";
  document.getElementById("first-audio").textContent = measured ? metrics.median_first_audio_ms + " ms" : "—";
  document.getElementById("clears").textContent = measured ? metrics.playback_clears : "—";
  document.querySelector(".live-results").dataset.phase = measured ? "ready" : valid ? "warming" : "offline";
  let note = "Live measurements are currently unavailable.";
  if (measured) note = "Timing and clears cover the latest " + metrics.sample_size + " conversations.";
  else if (valid && !enough) note = "Live timing and interruption counts appear after " + metrics.minimum_samples + " completed conversations.";
  document.getElementById("sample-note").textContent = note;
}

let timer;
let pending;

async function refresh() {
  clearTimeout(timer);
  pending?.abort();
  if (document.hidden) return;
  const request = new AbortController();
  pending = request;
  const timeout = setTimeout(() => request.abort(), 6000);
  try {
    const response = await fetch("https://di4n2g21j73ul.cloudfront.net/demo-status", {
      cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer", signal: request.signal,
    });
    if (!response.ok) throw new Error("Status unavailable");
    const data = await response.json();
    if (pending !== request || document.hidden) return;
    showAvailability(data.availability);
    showMetrics(data.metrics);
  } catch {
    if (pending !== request || document.hidden) return;
    showAvailability("unknown");
    showMetrics(null);
  } finally {
    clearTimeout(timeout);
    if (pending === request && !document.hidden) {
      pending = null;
      timer = setTimeout(refresh, 30000);
    }
  }
}

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) {
    showAvailability("checking");
    syncRoutes();
  }
  refresh();
});
document.getElementById("refresh-note").textContent = "Live stats refresh every 30 seconds";
showAvailability("checking");
refresh();
