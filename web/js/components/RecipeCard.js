import { button, h, openDialog } from "../dom.js";
import { icon } from "../icons.js";
import { renderMarkdown } from "../markdown.js";
import { isSaved, stepsFor, toggleSaved } from "../store.js";

function picture(recipe) {
  const frame = h("div", { class: "recipe-image" }, icon("utensils", 32));
  if (recipe.image) {
    const image = h("img", { alt: "", loading: "lazy", referrerpolicy: "no-referrer" });
    image.addEventListener("error", () => image.remove());
    image.src = recipe.image;
    frame.append(image);
  }
  return frame;
}

function facts(recipe) {
  const minutes = value => (value >= 60 ? `${Math.floor(value / 60)} h ${value % 60 || ""}${value % 60 ? " min" : ""}`.trim() : `${value} min`);
  const times = [["Prep", recipe.prep_minutes], ["Cook", recipe.cook_minutes]].filter(([, value]) => value != null);
  if (!times.length && recipe.total_minutes) times.push(["Total", recipe.total_minutes]);
  const fact = (name, text, title) => h("li", { title }, icon(name, 16), text);
  return h("ul", { class: "facts" },
    times.length ? times.map(([label, value]) => fact("clock", `${label} ${minutes(value)}`)) : fact("clock", "Time not stated"),
    fact("chef-hat", recipe.difficulty[0].toUpperCase() + recipe.difficulty.slice(1) + (recipe.difficulty_is_estimate ? " (est.)" : ""),
      recipe.difficulty_is_estimate ? `Estimated from ${recipe.ingredients.length} ingredients` : undefined),
    recipe.servings && fact("users", `Serves ${recipe.servings}`),
    recipe.calories && fact("flame", `${recipe.calories} kcal`));
}

function saveButton(recipe) {
  const node = h("button", { type: "button", class: "button secondary", onclick: () => { toggleSaved({ ...recipe, steps: stepsFor(recipe.url) }); draw(); } });
  function draw() {
    const saved = isSaved(recipe.url);
    node.replaceChildren(icon(saved ? "bookmark-check" : "bookmark", 18), h("span", {}, saved ? "Saved" : "Save recipe"));
    node.setAttribute("aria-pressed", saved);
  }
  draw();
  return node;
}

const group = (label, names, className) => names.length > 0 && h("div", { class: `needs ${className}` }, h("h4", {}, label), h("p", {}, names.join(", ")));

// `askForSteps` is given only while the agent still has this recipe in its latest suggestions.
export function openRecipe(recipe, askForSteps) {
  const steps = stepsFor(recipe.url) || recipe.steps;
  const canAsk = askForSteps && recipe.has_instructions;
  const source = h("a", { class: "button secondary", href: recipe.url, target: "_blank", rel: "noopener noreferrer" }, icon("external-link", 18), h("span", {}, `Open ${recipe.site}`));
  const dialog = openDialog(recipe.title, "recipe-dialog",
    picture(recipe),
    h("div", { class: "recipe-detail" },
      h("h2", {}, recipe.title), facts(recipe),
      group("You have", recipe.matched, "have"), group("Still needed", recipe.missing, "missing"), group("Check you have", recipe.pantry, "pantry"),
      h("h3", {}, "Step-by-step instructions"),
      steps ? h("div", { class: "prose" }, renderMarkdown(steps)) : h("p", { class: "muted" },
        canAsk ? "I can write these out from the recipe page." : "Follow the steps on the recipe page."),
      h("div", { class: "card-actions" },
        !steps && canAsk && button("Get the steps", { name: "sparkles", kind: "primary", onclick: () => { dialog.close(); askForSteps(); } }),
        saveButton(recipe), source)));
}

export function RecipeCard(recipe, { askForSteps } = {}) {
  return h("article", { class: "card recipe-card" }, picture(recipe),
    h("div", { class: "recipe-body" },
      h("h3", {}, recipe.title),
      h("a", { class: "source", href: recipe.url, target: "_blank", rel: "noopener noreferrer" }, recipe.site, icon("external-link", 13)),
      facts(recipe),
      group("You have", recipe.matched, "have"), group("Still needed", recipe.missing, "missing"),
      !recipe.missing.length && h("p", { class: "complete" }, icon("check", 16), "You have the main ingredients"),
      h("div", { class: "card-actions" },
        button("View recipe", { kind: "primary", onclick: () => openRecipe(recipe, askForSteps?.()) }), saveButton(recipe))));
}

export const RecipeGrid = (recipes, options) => h("div", { class: "recipe-grid" }, recipes.map((recipe, index) => RecipeCard(recipe, options?.(index))));
