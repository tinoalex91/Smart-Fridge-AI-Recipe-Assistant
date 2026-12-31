import { h } from "../dom.js";
import { icon } from "../icons.js";

const PROMPTS = ["What can I cook today?", "Suggest a healthy dinner.", "Find high-protein recipes.", "What can I make in 20 minutes?"];

export function Welcome({ onPhoto, onWrite, onSend }) {
  const feature = (name, title, text, onclick) => h("button", { type: "button", class: "card feature", onclick },
    h("span", { class: "feature-icon" }, icon(name)), h("strong", {}, title), h("span", {}, text));
  return h("section", { class: "welcome" },
    h("h2", {}, "Your fridge has ingredients. Let's make something delicious."),
    h("p", { class: "lead" }, "Upload a photo or tell me what's in your fridge. I'll help you discover recipes."),
    h("div", { class: "features" },
      feature("scan-line", "Scan Your Fridge", "Upload a refrigerator photo and identify ingredients.", onPhoto),
      feature("utensils", "Discover Recipes", "Get personalized recipes using available ingredients.", () => onWrite("I have ")),
      feature("leaf", "Reduce Food Waste", "Find creative ways to use ingredients before they expire.", () => onWrite("I want to use up "))),
    h("div", { class: "prompts", role: "group", "aria-label": "Suggestions" },
      PROMPTS.map(prompt => h("button", { type: "button", class: "prompt", onclick: () => onSend(prompt) }, prompt))));
}
