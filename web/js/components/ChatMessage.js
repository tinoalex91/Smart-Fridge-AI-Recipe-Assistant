import { h } from "../dom.js";
import { icon } from "../icons.js";
import { renderMarkdown } from "../markdown.js";
import { LoadingIndicator } from "./LoadingIndicator.js";

export function UserMessage(text, image) {
  return h("div", { class: "message user" },
    h("div", { class: "bubble" }, image && h("img", { src: image, alt: "Photo you sent" }), text && h("p", {}, text)));
}

export function AssistantMessage() {
  const loading = LoadingIndicator();
  const content = h("div", { class: "message-content" }, loading.node);
  let bubble = null, text = "";
  return {
    node: h("div", { class: "message assistant" }, h("span", { class: "avatar", "aria-hidden": "true" }, icon("chef-hat", 18)), content),
    progress: loading.update,
    append(value) {
      text += value;
      if (!text.trim()) return;
      if (!bubble) {
        bubble = h("div", { class: "bubble prose" });
        content.insertBefore(bubble, loading.node);
      }
      bubble.replaceChildren(...renderMarkdown(text));
    },
    // Later text starts a new bubble below whatever was added here.
    add(node) {
      content.insertBefore(node, loading.node.isConnected ? loading.node : null);
      bubble = null;
      text = "";
    },
    finish: loading.stop,
  };
}
