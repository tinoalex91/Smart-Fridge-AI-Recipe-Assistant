import { h, iconButton } from "../dom.js";
import { icon } from "../icons.js";

const ITEMS = [
  ["chat", "Chat", "message-square"],
  ["ingredients", "My ingredients", "carrot"],
  ["history", "Recipe history", "history"],
  ["saved", "Saved recipes", "bookmark"],
];

export function Sidebar({ onNewChat, onNavigate, onSettings }) {
  const counts = {}, links = {};
  const run = action => () => { close(); action(); };
  const link = (label, name, action) => h("button", { type: "button", class: "nav-item", onclick: run(action) }, icon(name), h("span", {}, label));

  const items = ITEMS.map(([view, label, name]) => {
    links[view] = link(label, name, () => onNavigate(view));
    counts[view] = h("span", { class: "nav-count", hidden: true });
    links[view].append(counts[view]);
    return links[view];
  });
  const nav = h("nav", { class: "sidebar", "aria-label": "Main" },
    h("div", { class: "sidebar-top" }, h("strong", {}, "Menu"), iconButton("Close menu", "x", { onclick: close })),
    link("New chat", "plus", onNewChat), items, h("div", { class: "sidebar-gap" }), link("Settings", "settings", onSettings));
  const backdrop = h("div", { class: "backdrop", onclick: close });

  function close() {
    document.body.classList.remove("menu-open");
  }
  return {
    nodes: [nav, backdrop],
    open() {
      document.body.classList.add("menu-open");
      nav.querySelector("button").focus();
    },
    close,
    update(view, values) {
      for (const [name, node] of Object.entries(links)) {
        if (name === view) node.setAttribute("aria-current", "page");
        else node.removeAttribute("aria-current");
        counts[name].textContent = values[name] || "";
        counts[name].hidden = !values[name];
      }
    },
  };
}
