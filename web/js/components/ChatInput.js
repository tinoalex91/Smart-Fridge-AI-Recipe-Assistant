import { h, iconButton } from "../dom.js";
import { icon } from "../icons.js";

const TYPES = ["image/jpeg", "image/png", "image/webp"];
export const DEFAULT_QUESTION = "What can I cook with these?";

export function ChatInput({ onSend }) {
  const hint = matchMedia("(max-width: 520px)").matches ? "Ingredients or recipe..." : "Tell me what's in your fridge or ask for a recipe...";
  let image = null, isBusy = false, maxMb = 10;
  const file = h("input", { type: "file", accept: ".jpg,.jpeg,.png,.webp", hidden: true, onchange: () => { attach(file.files[0]); file.value = ""; } });
  const text = h("textarea", { rows: 1, maxlength: 2000, "aria-label": "Message", placeholder: hint, oninput: resize, onkeydown });
  const send = h("button", { class: "send", "aria-label": "Send" }, icon("arrow-up"));
  const preview = h("div", { class: "preview", hidden: true });
  const problem = h("p", { class: "problem", role: "alert", hidden: true });
  const photo = iconButton("Add a photo", "image-plus", { onclick: () => file.click() });
  const form = h("form", { class: "composer", onsubmit: event => { event.preventDefault(); submit(); } },
    preview, problem, h("div", { class: "composer-row" }, photo, text, send), file);

  function resize() {
    text.style.height = "auto";
    // An empty box keeps its one-row height; it cannot be measured before it is on the page.
    if (text.value) text.style.height = `${Math.min(text.scrollHeight, 160)}px`;
    send.disabled = isBusy || !(text.value.trim() || image);
  }
  function onkeydown(event) {
    // Enter also confirms a word in some keyboards, which must not send the message.
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      submit();
    }
  }
  function setImage(value, name = "") {
    image = value;
    preview.hidden = !value;
    preview.replaceChildren(...(value ? [h("img", { src: value, alt: "" }), h("span", {}, name), iconButton("Remove photo", "x", { onclick: () => { setImage(null); text.focus(); } })] : []));
    resize();
  }
  function attach(chosen) {
    if (!chosen) return;
    const reason = !TYPES.includes(chosen.type) ? "Please choose a JPG, PNG or WEBP photo. iPhone HEIC photos need converting to JPG first."
      : chosen.size > maxMb * 1024 * 1024 ? `Please choose a photo smaller than ${maxMb} MB.` : "";
    problem.textContent = reason;
    problem.hidden = !reason;
    if (reason) return;
    const reader = new FileReader();
    reader.onload = () => { setImage(reader.result, chosen.name); text.focus(); };
    reader.readAsDataURL(chosen);
  }
  function submit() {
    const message = text.value.trim() || (image ? DEFAULT_QUESTION : "");
    if (isBusy || !message) return;
    const attached = image;
    text.value = "";
    problem.hidden = true;
    setImage(null);
    onSend(message, attached);
  }
  resize();
  return {
    node: form, attach, focus: () => text.focus(), choosePhoto: () => file.click(),
    fill(value) { text.value = value; resize(); text.focus(); },
    reset() { text.value = ""; problem.hidden = true; setImage(null); },
    setLimit(value) { maxMb = value; },
    setBusy(value) {
      isBusy = value;
      photo.disabled = value;
      form.classList.toggle("busy", value);
      resize();
    },
  };
}
