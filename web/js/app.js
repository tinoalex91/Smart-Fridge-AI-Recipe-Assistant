import { clearConversation, getSettings, streamChat } from "./api.js";
import { AssistantMessage, UserMessage } from "./components/ChatMessage.js";
import { ChatInput } from "./components/ChatInput.js";
import { Header } from "./components/Header.js";
import { IngredientCard } from "./components/IngredientCard.js";
import { RecipeGrid } from "./components/RecipeCard.js";
import { openSettings } from "./components/SettingsPanel.js";
import { Sidebar } from "./components/Sidebar.js";
import { Welcome } from "./components/Welcome.js";
import { button, h, openDialog } from "./dom.js";
import { addToHistory, attachSteps, clearHistory, recipeHistory, savedRecipes } from "./store.js";

// The agent keeps the conversation under this id, in the server's memory.
let threadId = crypto.randomUUID();
let agent = { ingredients: [], recipes: [], awaiting_confirmation: false };
let view = "chat", request = null, openCard = null, round = 0;

const ORDINALS = ["first", "second", "third", "fourth", "fifth"];
const log = h("div", { class: "log", role: "log", "aria-label": "Conversation" });
const panel = h("div", { class: "panel" });
const main = h("main", { class: "content" }, log, panel);
const composer = ChatInput({ onSend: send });
const sidebar = Sidebar({ onNewChat: newChat, onNavigate: navigate, onSettings: openSettings });
const header = Header({ onMenu: sidebar.open, onNewChat: newChat, onSettings: openSettings, onClear: confirmClear });

const isNearEnd = () => main.scrollHeight - main.scrollTop - main.clientHeight < 160;
const toEnd = () => { main.scrollTop = main.scrollHeight; };

function showWelcome() {
  log.replaceChildren(Welcome({ onPhoto: composer.choosePhoto, onWrite: composer.fill, onSend: send }));
}

function newChat() {
  request?.abort();
  threadId = crypto.randomUUID();
  agent = { ingredients: [], recipes: [], awaiting_confirmation: false };
  openCard = null;
  round += 1;
  composer.reset();
  showWelcome();
  navigate("chat");
  composer.focus();
}

function confirmClear() {
  const old = threadId;
  const dialog = openDialog("Clear conversation", "confirm-dialog",
    h("h2", {}, "Clear this conversation?"),
    h("p", {}, "The app will forget its messages and ingredients. Saved recipes and recipe history are kept."),
    h("div", { class: "card-actions" },
      button("Clear conversation", { kind: "primary", onclick: async () => {
        dialog.close();
        newChat();
        await clearConversation(old).catch(() => {});
      } }),
      button("Cancel", { onclick: () => dialog.close() })));
}

const emptyState = (title, text) => h("div", { class: "empty" }, h("h3", {}, title), h("p", { class: "muted" }, text));

function drawPanel() {
  if (view === "ingredients") {
    const waiting = agent.awaiting_confirmation;
    panel.replaceChildren(h("h2", {}, "My ingredients"),
      h("p", { class: "muted" }, "What the agent uses to find recipes in this conversation."),
      waiting ? emptyState("Your photo is waiting", "Go back to the chat and confirm the detected ingredients first.")
        : agent.ingredients.length ? IngredientCard({
          title: "In your kitchen", items: agent.ingredients, submitLabel: "Save changes", editing: true, needsChange: true,
          onSubmit: message => send(message),
        }) : emptyState("No ingredients yet", "Send a photo or type what you have in the chat."));
  } else if (view === "history" || view === "saved") {
    const recipes = view === "saved" ? savedRecipes() : recipeHistory();
    panel.replaceChildren(
      h("div", { class: "panel-heading" }, h("h2", {}, view === "saved" ? "Saved recipes" : "Recipe history"),
        view === "history" && recipes.length > 0 && button("Clear history", { name: "trash-2", onclick: clearHistory })),
      h("p", { class: "muted" }, "Stored in this browser only."),
      recipes.length ? RecipeGrid(recipes)
        : view === "saved" ? emptyState("Nothing saved yet", "Choose Save recipe on a suggestion to keep it here.")
          : emptyState("No recipes yet", "Recipes the agent suggests will appear here."));
  }
}

function updateNavigation() {
  sidebar.update(view, { ingredients: agent.ingredients.length, saved: savedRecipes().length });
}

function navigate(next) {
  view = next;
  log.hidden = view !== "chat";
  panel.hidden = view === "chat";
  composer.node.hidden = view !== "chat";
  drawPanel();
  updateNavigation();
  if (view === "chat" && !log.querySelector(".welcome")) toEnd();
  else main.scrollTop = 0;
}

function ingredientCard(state) {
  openCard = IngredientCard({
    title: "Detected ingredients",
    hint: "Please check this list. Percentages are the model's estimates, and a photo can't show whether food is fresh.",
    items: state.detected, uncertain: state.uncertain, submitLabel: "Confirm ingredients",
    onSubmit: message => send(message || "Yes"),
  });
  return openCard;
}

function recipeSection(recipes) {
  round += 1;
  const mine = round;
  return h("section", { class: "recipes" },
    RecipeGrid(recipes, index => ({
      // The agent knows recipes by position, so older cards must not ask for "the second recipe".
      askForSteps: () => mine === round && ORDINALS[index] && (() => send(`Give me the ${ORDINALS[index]} recipe.`)),
    })),
    button("Generate another recipe", { name: "refresh-cw", onclick: () => send("Suggest another recipe.") }));
}

async function send(text, image = null) {
  if (request) return;
  if (view !== "chat") navigate("chat");
  log.querySelector(".welcome")?.remove();
  openCard?.finish();
  openCard = null;

  const mine = request = new AbortController();
  const reply = AssistantMessage();
  const asked = UserMessage(text, image);
  asked.querySelector("img")?.addEventListener("load", toEnd);
  log.append(asked, reply.node);
  composer.setBusy(true);
  document.body.classList.add("busy");
  toEnd();

  const parts = new Set();
  let steps = "", after = "", state = null;
  try {
    for await (const event of streamChat({ thread_id: threadId, text, image }, mine.signal)) {
      const follow = isNearEnd();
      if (event.type === "progress") reply.progress(event.text);
      else if (event.type === "state") state = event;
      else if (event.part === "ingredients" || event.part === "recipes") parts.add(event.part);
      // Text after the recipes waits until their cards are in place.
      else if (parts.has("recipes")) after += event.text;
      else reply.append(event.text);
      if (event.part === "steps") steps += event.text;
      if (follow) toEnd();
    }
    if (state) {
      agent = state;
      if (parts.has("ingredients")) reply.add(ingredientCard(state));
      if (parts.has("recipes")) {
        addToHistory(state.recipes);
        reply.add(recipeSection(state.recipes));
        reply.append(after.trim());
      }
      const opened = state.recipes[state.selected_recipe - 1];
      if (steps && opened) attachSteps(opened.url, steps.trim());
    } else {
      reply.append("\n\nThe reply stopped early. Please try again.");
    }
  } catch (error) {
    if (!mine.signal.aborted) reply.append(error instanceof TypeError ? "I can't reach the app. Is web.py still running?" : error.message);
  }
  reply.finish();
  if (request !== mine) return;
  request = null;
  composer.setBusy(false);
  document.body.classList.remove("busy");
  updateNavigation();
  if (parts.size) reply.node.scrollIntoView({ block: "start" });
  else if (isNearEnd()) toEnd();
}

addEventListener("recipes-changed", () => {
  updateNavigation();
  if (view === "history" || view === "saved") drawPanel();
});
addEventListener("keydown", event => { if (event.key === "Escape") sidebar.close(); });
addEventListener("dragover", event => { event.preventDefault(); document.body.classList.add("dragging"); });
addEventListener("dragleave", event => { if (!event.relatedTarget) document.body.classList.remove("dragging"); });
addEventListener("drop", event => {
  event.preventDefault();
  document.body.classList.remove("dragging");
  if (request) return;
  navigate("chat");
  composer.attach(event.dataTransfer.files[0]);
});

document.body.append(header, h("div", { class: "layout" }, ...sidebar.nodes, h("div", { class: "column" }, main, composer.node)));
showWelcome();
navigate("chat");
getSettings().then(settings => composer.setLimit(settings.max_image_mb)).catch(() => {});
