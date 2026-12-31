// Saved recipes and recipe history live in this browser only.
const KEYS = { saved: "smart-fridge.saved", history: "smart-fridge.history" };
const HISTORY_LIMIT = 60;

function read(name) {
  try {
    const value = JSON.parse(localStorage.getItem(KEYS[name]));
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

function write(name, recipes) {
  try {
    localStorage.setItem(KEYS[name], JSON.stringify(recipes));
  } catch {
    // Storage can be full or blocked; the conversation itself still works.
  }
  dispatchEvent(new Event("recipes-changed"));
}

export const savedRecipes = () => read("saved");
export const recipeHistory = () => read("history");
export const isSaved = url => read("saved").some(recipe => recipe.url === url);
export const clearHistory = () => write("history", []);

export function toggleSaved(recipe) {
  const saved = read("saved");
  const others = saved.filter(item => item.url !== recipe.url);
  write("saved", others.length < saved.length ? others : [recipe, ...saved]);
}

export function addToHistory(recipes) {
  const urls = new Set(recipes.map(recipe => recipe.url));
  write("history", [...recipes, ...read("history").filter(recipe => !urls.has(recipe.url))].slice(0, HISTORY_LIMIT));
}

// Keeps the steps the agent wrote, so that a saved recipe can show them again.
export function attachSteps(url, steps) {
  for (const name of Object.keys(KEYS)) {
    const recipes = read(name);
    const recipe = recipes.find(item => item.url === url);
    if (recipe) {
      recipe.steps = steps;
      write(name, recipes);
    }
  }
}

export const stepsFor = url => [...read("history"), ...read("saved")].find(recipe => recipe.url === url && recipe.steps)?.steps;
