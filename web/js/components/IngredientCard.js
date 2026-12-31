import { button, h } from "../dom.js";
import { icon } from "../icons.js";
import { IngredientChip } from "./IngredientChip.js";

const same = (a, b) => a.name.toLowerCase() === b.name.toLowerCase();

// The agent reads this form directly, so edits never depend on how the model understands them.
export function editMessage(removed, added) {
  return [removed.length && `Remove: ${removed.join(", ")}.`, added.length && `Add: ${added.join(", ")}.`].filter(Boolean).join(" ");
}

// Used for a detected list (`uncertain`, confirm button) and for the saved list on "My ingredients".
export function IngredientCard({ title, hint, items, uncertain = [], submitLabel, editing = false, needsChange = false, onSubmit }) {
  let kept = [...items], unsure = [...uncertain], isEditing = editing, isDone = false;
  const card = h("section", { class: "card ingredient-card" });

  function submit() {
    const removed = items.filter(item => !kept.some(other => same(item, other))).map(item => item.name);
    const added = kept.filter(item => !items.some(other => same(item, other))).map(item => item.name);
    onSubmit(editMessage(removed, added));
  }
  function add(value) {
    for (const name of value.split(/[,\n]/).map(part => part.replace(/[.:]/g, " ").trim().slice(0, 40)).filter(Boolean)) {
      const item = { name: name[0].toUpperCase() + name.slice(1), category: "Added by you" };
      if (!kept.some(other => same(item, other))) kept.push(item);
      unsure = unsure.filter(other => !same(item, other));
    }
    draw();
    card.querySelector("input")?.focus();
  }
  function draw() {
    const canEdit = isEditing && !isDone;
    const changed = editMessage(
      items.filter(item => !kept.some(other => same(item, other))).map(item => item.name),
      kept.filter(item => !items.some(other => same(item, other))).map(item => item.name));
    const input = h("input", { type: "text", placeholder: "Add an ingredient", "aria-label": "Add an ingredient", maxlength: 200 });
    card.replaceChildren(
      h("div", { class: "card-heading" }, icon("carrot"), h("h2", {}, title), h("span", { class: "count" }, String(kept.length))),
      hint && h("p", { class: "muted" }, hint) || "",
      h("div", { class: "chips" }, kept.map(item => IngredientChip(item, {
        onRemove: canEdit && (() => { kept = kept.filter(other => other !== item); draw(); }),
      })), !kept.length && h("p", { class: "muted" }, "Nothing here yet.")),
      unsure.length && !isDone ? h("div", { class: "unsure" },
        h("h3", {}, "Not sure about these"), h("p", { class: "muted" }, "They are left out unless you add them."),
        h("div", { class: "chips" }, unsure.map(item => IngredientChip(item, {
          onAdd: () => { kept.push(item); unsure = unsure.filter(other => other !== item); draw(); },
        })))) : "",
      canEdit ? h("form", { class: "add-row", onsubmit: event => { event.preventDefault(); if (input.value.trim()) add(input.value); } },
        input, h("button", { class: "button secondary" }, "Add")) : "",
      isDone ? "" : h("div", { class: "card-actions" },
        button(submitLabel, { name: "check", kind: "primary", disabled: !kept.length || (needsChange && !changed), onclick: submit }),
        !editing && button(isEditing ? "Done editing" : "Edit ingredients", { name: "pencil", onclick: () => { isEditing = !isEditing; draw(); } })));
  }
  draw();
  // Once answered, the card stays in the conversation as a record.
  card.finish = () => { isDone = true; draw(); };
  return card;
}
