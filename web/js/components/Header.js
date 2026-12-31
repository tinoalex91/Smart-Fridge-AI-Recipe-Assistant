import { button, h, iconButton } from "../dom.js";
import { icon } from "../icons.js";

export function Header({ onMenu, onNewChat, onSettings, onClear }) {
  return h("header", { class: "header" },
    iconButton("Open menu", "menu", { class: "icon-button menu-button", onclick: onMenu }),
    h("div", { class: "brand" },
      h("span", { class: "brand-mark" }, icon("refrigerator", 22)),
      h("div", {}, h("h1", {}, "Smart Fridge AI"), h("p", {}, "Your intelligent kitchen companion"))),
    h("div", { class: "header-actions" },
      button("New chat", { name: "plus", class: "button primary new-chat", "aria-label": "New chat", onclick: onNewChat }),
      iconButton("Settings", "settings", { onclick: onSettings }),
      iconButton("Clear conversation", "trash-2", { onclick: onClear })));
}
