// A reroll is prompted without the agent lore of the swipe it replaces, through the real generate route.
//
// The new swipe is saved only after the reply is written, so while a reroll was prompted the old swipe
// was still the shown one and the lore the Lorebook Keeper took from it still injected. The route now
// sets that lore aside before the prompt is built and settles it once the request ends: a saved reroll
// leaves it kept on the old swipe, a failed one puts it back.
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";

const dir = mkdtempSync(join(tmpdir(), "marinara-keeper-reroll-prompt-"));
process.env.DATA_DIR = dir;
process.env.FILE_STORAGE_DIR = join(dir, "storage");
process.env.NODE_ENV = "test";
process.env.MARINARA_LITE = "true";
process.env.LOG_LEVEL = "silent";
const requireServer = createRequire(new URL("../../../packages/server/package.json", import.meta.url));
const Fastify = requireServer("fastify") as typeof import("fastify").default;
const { getDB, closeDB } = await import("../../../packages/server/src/db/connection.js");
const { eq } = await import("../../../packages/server/src/db/file-query.js");
const { lorebookEntries } = await import("../../../packages/server/src/db/schema/lorebooks.js");
const { generateRoutes } = await import("../../../packages/server/src/routes/generate.routes.js");
const { createChatsStorage, readSwipeAgentLore } =
  await import("../../../packages/server/src/services/storage/chats.storage.js");
const { createConnectionsStorage } =
  await import("../../../packages/server/src/services/storage/connections.storage.js");
const { createLorebooksStorage } = await import("../../../packages/server/src/services/storage/lorebooks.storage.js");

let fail = false;
const prompts: string[] = [];
const provider = createServer(async (req, res) => {
  const chunks: Buffer[] = [];
  for await (const chunk of req) chunks.push(Buffer.from(chunk));
  const raw = Buffer.concat(chunks).toString();
  prompts.push(raw);
  if (fail) {
    res.writeHead(500, { "content-type": "application/json" });
    res.end(JSON.stringify({ error: { message: "fixture failure" } }));
    return;
  }
  const body = JSON.parse(raw);
  const content = "The ferry horn sounds once.";
  if (body.stream) {
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.end(
      `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content }, finish_reason: null }] })}\n\ndata: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] })}\n\ndata: [DONE]\n\n`,
    );
  } else {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(
      JSON.stringify({ choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }] }),
    );
  }
});
const db = await getDB();
const chats = createChatsStorage(db);
const lorebooks = createLorebooksStorage(db);
const app = Fastify();
app.decorate("db", db);
await app.register(generateRoutes, { prefix: "/api/generate" });
try {
  await new Promise<void>((done) => provider.listen(0, "127.0.0.1", done));
  const address = provider.address();
  assert.ok(address && typeof address === "object");
  const connection = await createConnectionsStorage(db).create({
    name: "Local fixture",
    provider: "custom",
    baseUrl: `http://127.0.0.1:${address.port}/v1`,
    model: "fixture",
    apiKey: "fixture",
  } as never);
  const chat = (await chats.create({
    name: "Reroll prompt",
    mode: "conversation",
    characterIds: [],
    connectionId: connection.id,
    promptPresetId: null,
  } as never))!;
  await chats.patchMetadata(chat.id, { enableAgents: false });
  await chats.createMessage({ chatId: chat.id, role: "user", content: "Tell me about the harbor." } as never);
  const reply = (await chats.createMessage({
    chatId: chat.id,
    role: "assistant",
    content: "A stranger steps off the night ferry.",
  } as never))!;
  const book = (await lorebooks.create({ name: "Keeper notes", chatId: chat.id } as never))!;
  await lorebooks.createEntry({
    lorebookId: book.id,
    name: "Harbor",
    content: "MANUAL-HARBOR-NOTE: the harbor is quiet.",
    keys: ["harbor"],
  } as never);
  const swipeZeroLore = (await lorebooks.createEntry({
    lorebookId: book.id,
    name: "Ferry ledger",
    content: "SWIPE-ZERO-LORE: a stranger arrived on the night ferry.",
    keys: ["harbor"],
    sourceAgentId: "lorebook-keeper",
    sourceMessageRefs: [{ id: reply.id, swipeIndex: 0 }],
  } as never))!;
  const entry = async () =>
    (await db.select().from(lorebookEntries).where(eq(lorebookEntries.id, swipeZeroLore.id)))[0] ?? null;
  const regenerate = async () => {
    prompts.length = 0;
    const response = await app.inject({
      method: "POST",
      url: "/api/generate/",
      payload: { chatId: chat.id, regenerateMessageId: reply.id },
    });
    assert.equal(response.statusCode, 200, response.body);
    return response.body;
  };

  // A failed reroll leaves the shown swipe's lore as it was.
  fail = true;
  const failed = await regenerate();
  assert.ok(failed.includes('"type":"error"'), failed);
  assert.ok(prompts.length > 0, "the provider was asked");
  assert.ok(
    prompts.every((prompt) => prompt.includes("MANUAL-HARBOR-NOTE")),
    "lorebooks inject in this chat",
  );
  assert.ok(
    prompts.every((prompt) => !prompt.includes("SWIPE-ZERO-LORE")),
    "the reroll is not prompted with the replaced swipe's lore",
  );
  assert.equal((await chats.getMessage(reply.id))?.activeSwipeIndex, 0);
  assert.equal((await entry())?.content, "SWIPE-ZERO-LORE: a stranger arrived on the night ferry.");
  assert.equal(readSwipeAgentLore((await chats.getMessage(reply.id))?.extra), null, "nothing left set aside");

  // A saved reroll keeps the old swipe's lore on that swipe.
  fail = false;
  const saved = await regenerate();
  assert.ok(!saved.includes('"type":"error"'), saved);
  assert.ok(prompts.every((prompt) => !prompt.includes("SWIPE-ZERO-LORE")));
  assert.equal((await chats.getMessage(reply.id))?.activeSwipeIndex, 1);
  assert.equal(await entry(), null, "the old swipe's lore is not live under the new swipe");
  const kept = readSwipeAgentLore((await chats.getSwipes(reply.id)).find((swipe: any) => swipe.index === 0)?.extra);
  assert.deepEqual(
    kept?.entries.map((item) => item.id),
    [swipeZeroLore.id],
  );

  // Going back to the old swipe brings its lore back.
  await chats.setActiveSwipe(reply.id, 0);
  assert.equal((await entry())?.content, "SWIPE-ZERO-LORE: a stranger arrived on the night ferry.");
  console.log("Lorebook keeper reroll prompt regression passed.");
} finally {
  provider.closeAllConnections();
  await new Promise<void>((done) => provider.close(() => done()));
  await app.close();
  await closeDB();
  rmSync(dir, { recursive: true, force: true });
}
