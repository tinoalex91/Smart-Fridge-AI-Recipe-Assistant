import { icon } from "./icons.js";

// Creates an element. Text is always added as text, so page content can never become HTML.
export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, value);
  }
  node.append(...children.flat().filter(child => child !== null && child !== undefined && child !== false));
  return node;
}

export function button(label, { name, kind = "secondary", ...props } = {}) {
  return h("button", { type: "button", class: `button ${kind}`, ...props }, name && icon(name, 18), h("span", {}, label));
}

export function iconButton(label, name, props = {}) {
  return h("button", { type: "button", class: "icon-button", "aria-label": label, title: label, ...props }, icon(name));
}

// A modal that closes on Escape, on its close button and on a click outside.
export function openDialog(title, className, ...content) {
  const dialog = h("dialog", { class: `dialog ${className}`, "aria-label": title },
    h("div", { class: "dialog-body" }, iconButton("Close", "x", { class: "icon-button dialog-close", onclick: () => dialog.close() }), content));
  dialog.addEventListener("click", event => { if (event.target === dialog) dialog.close(); });
  dialog.addEventListener("close", () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
  return dialog;
}
