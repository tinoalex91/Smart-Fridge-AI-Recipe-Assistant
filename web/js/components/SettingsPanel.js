import { getSettings } from "../api.js";
import { h, openDialog } from "../dom.js";

export async function openSettings() {
  const content = h("div", {}, h("p", { class: "muted" }, "Loading..."));
  openDialog("Settings", "settings-dialog", h("h2", {}, "Settings"), content);
  try {
    const settings = await getSettings();
    const provider = settings.provider === "ollama" ? "Ollama, on this computer" : "Hugging Face, hosted";
    const rows = [
      ["Provider", provider], ["Text model", settings.text_model], ["Vision model", settings.vision_model],
      ["Temperature", settings.temperature], ["Maximum tokens", settings.max_output_tokens],
      ["Request timeout", `${settings.request_timeout} seconds`], ["Maximum retries", settings.max_retries],
      ["LangSmith tracing", settings.tracing ? "On" : "Off"],
    ];
    content.replaceChildren(
      h("dl", { class: "settings" }, rows.map(([name, value]) => h("div", {}, h("dt", {}, name), h("dd", {}, String(value))))),
      settings.tracing ? h("p", { class: "muted" }, "While tracing is on, messages and photos are sent to your LangSmith account.") : "",
      h("p", { class: "muted" }, "These values are read-only here. To change them, edit the .env file and restart the app."));
  } catch (error) {
    content.replaceChildren(h("p", { class: "problem" }, error.message));
  }
}
