import { h } from "./dom.js";

function inline(text) {
  const parts = [];
  let last = 0;
  for (const match of text.matchAll(/\*\*(.+?)\*\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])/g)) {
    parts.push(text.slice(last, match.index));
    if (match[1]) parts.push(h("strong", {}, match[1]));
    else if (match[3]) parts.push(h("a", { href: match[3], target: "_blank", rel: "noopener noreferrer" }, match[2]));
    else parts.push(h("em", {}, match[4]));
    last = match.index + match[0].length;
  }
  return [...parts, text.slice(last)];
}

// The small part of Markdown that the agent writes: paragraphs, headings, lists, bold and links.
export function renderMarkdown(text) {
  const blocks = [];
  let list = null;
  for (const line of text.split("\n")) {
    const item = line.match(/^\s*(?:([-*])|(\d+)[.)])\s+(.*)/);
    if (item) {
      const tag = item[1] ? "ul" : "ol";
      if (list?.localName !== tag) {
        list = h(tag, { start: item[2] });
        blocks.push(list);
      }
      list.append(h("li", {}, inline(item[3])));
    } else if (line.trim() && !/^[-*_]{3,}$/.test(line.trim())) {
      list = null;
      const heading = line.match(/^#+\s*(.*)/);
      blocks.push(heading ? h("h3", {}, inline(heading[1])) : h("p", {}, inline(line.replace(/^>\s*/, ""))));
    }
  }
  return blocks;
}
