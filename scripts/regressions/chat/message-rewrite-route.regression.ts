// The message rewrite route behind /rewrite: a rewrite becomes the message's active swipe and the original stays as
// swipe 0, the model sees the earlier messages (already rewritten ones as rewritten, hidden ones not at all) but
// never the later ones, and a refused request or an empty answer changes nothing. Drives the real route on a fresh
// database in a temporary folder, against a fake OpenAI-compatible model.
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { runNamedCases } from "../fixtures/named-cases.ts";

const dataDir = mkdtempSync(join(tmpdir(), "marinara-message-rewrite-route-"));
process.env.DATA_DIR = dataDir;
process.env.FILE_STORAGE_DIR = join(dataDir, "storage");
process.env.NODE_ENV = "test";
process.env.MARINARA_LITE = "true";
process.env.LOG_LEVEL = "silent";

const { default: Fastify } = await import("../../../packages/server/node_modules/fastify/fastify.js");
const { getDB, closeDB } = await import("../../../packages/server/src/db/connection.js");
const { chatMessageRewriteRoutes, MESSAGE_REWRITE_SYSTEM_PROMPT } =
  await import("../../../packages/server/src/routes/chat-message-rewrite.routes.js");
const { createChatsStorage } = await import("../../../packages/server/src/services/storage/chats.storage.js");
const { createCharactersStorage } =
  await import("../../../packages/server/src/services/storage/characters.storage.js");
const { createConnectionsStorage } =
  await import("../../../packages/server/src/services/storage/connections.storage.js");
const { characterDataSchema } = await import("../../../packages/shared/dist/index.js");

const db = await getDB();
const chats = createChatsStorage(db);
const app = Fastify();
app.decorate("db", db);
await app.register(chatMessageRewriteRoutes, { prefix: "/api/chats" });

type ModelRequest = { messages: Array<{ role: string; content: string }> };
const modelRequests: ModelRequest[] = [];
let nextAnswer = "";
const model = createServer((request, response) => {
  let body = "";
  request.on("data", (chunk) => (body += chunk));
  request.on("end", () => {
    modelRequests.push(JSON.parse(body) as ModelRequest);
    response.setHeader("content-type", "application/json");
    response.end(
      JSON.stringify({ choices: [{ message: { role: "assistant", content: nextAnswer }, finish_reason: "stop" }] }),
    );
  });
});

const rewrite = (chatId: string, messageId: string, instruction: unknown, answer = "") => {
  nextAnswer = answer;
  return app.inject({
    method: "POST",
    url: `/api/chats/${chatId}/messages/${messageId}/rewrite`,
    payload: { instruction },
  });
};
const lastPrompt = () => {
  const request = modelRequests.at(-1);
  assert(request, "the model was called");
  assert.equal(request.messages[0]?.content, MESSAGE_REWRITE_SYSTEM_PROMPT);
  return request.messages.at(-1)!.content;
};
const swipeContents = async (messageId: string) =>
  (await chats.getSwipes(messageId))
    .sort((a: { index: number }, b: { index: number }) => a.index - b.index)
    .map((swipe: { content: string }) => swipe.content);

try {
  await new Promise<void>((resolve) => model.listen(0, "127.0.0.1", resolve));
  const address = model.address();
  assert(address && typeof address === "object");
  const connection = await createConnectionsStorage(db).create({
    name: "Rewrite fixture",
    provider: "custom",
    model: "fixture",
    apiKey: "fixture",
    baseUrl: `http://127.0.0.1:${address.port}/v1`,
    maxContext: 32_768,
  });
  assert(connection);
  const mira = await createCharactersStorage(db).create(characterDataSchema.parse({ name: "Mira" }));
  assert(mira);

  const chat = await chats.create({
    name: "Gate",
    mode: "roleplay",
    characterIds: [mira.id],
    connectionId: connection.id,
  });
  assert(chat);
  const post = async (role: string, content: string) => {
    const message = await chats.createMessage({
      chatId: chat.id,
      role,
      characterId: role === "assistant" ? mira.id : null,
      content,
    });
    assert(message);
    return message.id;
  };
  const aside = await post("user", "(OOC: this line is hidden from the AI.)");
  await chats.updateMessageExtra(aside, { hiddenFromAI: true });
  const arrive = await post("user", "We reach the gate.");
  const greet = await post("assistant", "Mira smiles and waves you through.");
  const thank = await post("user", "Thanks, Mira!");
  const nod = await post("assistant", "She nods.");
  const note = await post("system", "Scene note.");

  await runNamedCases([
    {
      name: "a rewritten reply becomes the active swipe and the original stays as swipe 0",
      async run() {
        const response = await rewrite(
          chat.id,
          greet,
          "Make Mira hostile",
          "```\nMira scowls and blocks the gate.\n```",
        );
        assert.equal(response.statusCode, 200, response.body);
        assert.equal(response.json().content, "Mira scowls and blocks the gate.", "the code fence is removed");
        assert.equal(response.json().activeSwipeIndex, 1);
        assert.deepEqual(await swipeContents(greet), [
          "Mira smiles and waves you through.",
          "Mira scowls and blocks the gate.",
        ]);
      },
    },
    {
      name: "the model sees the earlier messages, the target and the instruction, but no later or hidden message",
      async run() {
        const prompt = lastPrompt();
        assert.match(prompt, /<message speaker="User">\nWe reach the gate\.\n<\/message>/);
        assert.match(
          prompt,
          /The message to rewrite:\n<message speaker="Mira">\nMira smiles and waves you through\.\n<\/message>/,
        );
        assert.match(prompt, /Instruction: Make Mira hostile/);
        for (const absent of ["Thanks, Mira!", "She nods.", "hidden from the AI"]) {
          assert.ok(!prompt.includes(absent), `the prompt leaves out "${absent}"`);
        }
      },
    },
    {
      name: "a later message is rewritten against the earlier rewrite, and the user's own message can be rewritten",
      async run() {
        const response = await rewrite(chat.id, thank, "Make Mira hostile", "Fine, I'll find another way in.");
        assert.equal(response.statusCode, 200, response.body);
        const prompt = lastPrompt();
        assert.ok(prompt.includes("Mira scowls and blocks the gate."), "the earlier message is sent as rewritten");
        assert.ok(!prompt.includes("Mira smiles"), "the replaced swipe is not sent");
        assert.deepEqual(await swipeContents(thank), ["Thanks, Mira!", "Fine, I'll find another way in."]);
      },
    },
    {
      name: "a refused request calls no model and changes nothing",
      async run() {
        const other = await chats.create({ name: "Other", mode: "roleplay", characterIds: [], connectionId: connection.id });
        assert(other);
        const game = await chats.create({ name: "Game", mode: "game", characterIds: [], connectionId: connection.id });
        assert(game);
        const gameMessage = await chats.createMessage({ chatId: game.id, role: "assistant", content: "A turn." });
        assert(gameMessage);
        const before = modelRequests.length;
        const refusals: Array<[string, string, unknown, number]> = [
          [chat.id, nod, "   ", 400],
          [chat.id, nod, undefined, 400],
          [chat.id, note, "Shorter", 400],
          [other.id, nod, "Shorter", 404],
          [chat.id, "missing-message", "Shorter", 404],
          [game.id, gameMessage.id, "Shorter", 400],
        ];
        for (const [chatId, messageId, instruction, status] of refusals) {
          const response = await rewrite(chatId, messageId, instruction, "Should not be saved.");
          assert.equal(response.statusCode, status, `${messageId} with ${JSON.stringify(instruction)}: ${response.body}`);
        }
        assert.equal(modelRequests.length, before, "no refused request reached the model");
        assert.deepEqual(await swipeContents(nod), ["She nods."]);
        assert.deepEqual(await swipeContents(note), ["Scene note."]);
      },
    },
    {
      name: "an empty answer adds no swipe",
      async run() {
        const response = await rewrite(chat.id, nod, "Shorter", "  \n ");
        assert.equal(response.statusCode, 502, response.body);
        assert.deepEqual(await swipeContents(nod), ["She nods."]);
        assert.equal((await chats.getMessage(nod))?.content, "She nods.");
      },
    },
  ]);
} finally {
  await app.close();
  await new Promise((resolve) => model.close(resolve));
  await closeDB();
  rmSync(dataDir, { recursive: true, force: true });
}
