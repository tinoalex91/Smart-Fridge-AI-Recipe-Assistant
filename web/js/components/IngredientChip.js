import { h } from "../dom.js";
import { icon } from "../icons.js";

// `onRemove` adds a remove button. `onAdd` turns the whole chip into an "add" button.
export function IngredientChip(item, { onRemove, onAdd } = {}) {
  const details = [
    h("span", { class: "chip-name" }, item.name),
    item.confidence != null && h("span", { class: "chip-confidence" }, `${Math.round(item.confidence * 100)}%`),
    h("span", { class: "chip-category" }, item.category),
  ];
  if (onAdd) {
    return h("button", { type: "button", class: "chip uncertain", "aria-label": `Add ${item.name}`, onclick: onAdd }, icon("plus", 14), details);
  }
  return h("span", { class: "chip" }, details,
    onRemove && h("button", { type: "button", class: "chip-remove", "aria-label": `Remove ${item.name}`, onclick: onRemove }, icon("x", 14)));
}
