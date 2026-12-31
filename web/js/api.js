async function post(path, body, signal) {
  const response = await fetch(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
  });
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.error || "The app could not handle that request.");
  }
  return response;
}

// Yields each event as the agent produces it: progress, token, error and a final state.
export async function* streamChat(body, signal) {
  const response = await post("/api/chat", body, signal);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    const lines = (buffer + value).split("\n");
    buffer = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
  if (buffer) yield JSON.parse(buffer);
}

export const clearConversation = threadId => post("/api/clear", { thread_id: threadId });

export async function getSettings() {
  const response = await fetch("/api/settings");
  if (!response.ok) throw new Error("Settings could not be loaded.");
  return response.json();
}
