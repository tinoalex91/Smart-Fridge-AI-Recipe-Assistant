import { h } from "../dom.js";

// Shows only the step the agent reported last. Finished steps are not listed or ticked off.
export function LoadingIndicator() {
  const label = h("span", {}, "Sending...");
  const time = h("span", { class: "elapsed", "aria-hidden": "true" });
  const started = Date.now();
  const timer = setInterval(() => { time.textContent = `${Math.round((Date.now() - started) / 1000)}s`; }, 1000);
  const node = h("div", { class: "loading", role: "status" }, h("span", { class: "dots", "aria-hidden": "true" }, h("i"), h("i"), h("i")), label, time);
  return { node, update: text => { label.textContent = text; }, stop: () => { clearInterval(timer); node.remove(); } };
}
