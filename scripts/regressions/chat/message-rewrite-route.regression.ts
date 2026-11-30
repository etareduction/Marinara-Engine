// The routes behind /rewrite, run through the real reply prompt (POST /api/generate/dryRun) against a fake
// OpenAI-compatible model: a rewrite sees the character card and the history before the message but nothing after
// it, becomes the message's active swipe marked with its batch, and keeps the original; the plan route returns the
// messages the model names; undo takes a whole batch back and shows each message's earlier swipe again; refused
// requests and empty answers change nothing. Uses a fresh database in a temporary folder.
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
const { generateRoutes } = await import("../../../packages/server/src/routes/generate.routes.js");
const { chatMessageRewriteRoutes } = await import("../../../packages/server/src/routes/chat-message-rewrite.routes.js");
const { createChatsStorage } = await import("../../../packages/server/src/services/storage/chats.storage.js");
const { createCharactersStorage } = await import("../../../packages/server/src/services/storage/characters.storage.js");
const { createConnectionsStorage } =
  await import("../../../packages/server/src/services/storage/connections.storage.js");
const { createPromptsStorage } = await import("../../../packages/server/src/services/storage/prompts.storage.js");
const { characterDataSchema } = await import("../../../packages/shared/dist/index.js");

const db = await getDB();
const chats = createChatsStorage(db);
const app = Fastify();
app.decorate("db", db);
app.decorate("activeGenerations", new Map());
await app.register(generateRoutes, { prefix: "/api/generate" });
await app.register(chatMessageRewriteRoutes, { prefix: "/api/chats" });

/** Every prompt the model received, its messages joined, and the answers it gives, in order. */
const prompts: string[] = [];
const answers: string[] = [];
const model = createServer(async (request, response) => {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(Buffer.from(chunk));
  const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as {
    stream?: boolean;
    messages: Array<{ content: unknown }>;
  };
  prompts.push(
    body.messages
      .map((message) => (typeof message.content === "string" ? message.content : JSON.stringify(message.content)))
      .join("\n"),
  );
  const content = answers.shift() ?? "";
  if (body.stream) {
    response.writeHead(200, { "content-type": "text/event-stream" });
    response.end(
      `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content }, finish_reason: "stop" }] })}\n\ndata: [DONE]\n\n`,
    );
    return;
  }
  response.setHeader("content-type", "application/json");
  response.end(JSON.stringify({ choices: [{ message: { role: "assistant", content }, finish_reason: "stop" }] }));
});

const post = (url: string, payload: Record<string, unknown>, answer?: string) => {
  if (answer !== undefined) answers.push(answer);
  return app.inject({ method: "POST", url, payload });
};
const swipes = async (messageId: string) =>
  (await chats.getSwipes(messageId))
    .sort((a: { index: number }, b: { index: number }) => a.index - b.index)
    .map((swipe: { content: string; extra?: unknown }) => ({
      content: swipe.content,
      mark: (typeof swipe.extra === "string" ? JSON.parse(swipe.extra) : (swipe.extra ?? {})).modelRewrite,
    }));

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
    maxTokensOverride: 1024,
  });
  assert(connection);
  const mira = await createCharactersStorage(db).create(
    characterDataSchema.parse({ name: "Mira", description: "MIRA_CARD: a gate warden." }),
  );
  assert(mira);
  const presets = createPromptsStorage(db);
  const preset = await presets.create({ name: "Rewrite fixture", parameters: { maxTokens: 512 }, wrapFormat: "xml" });
  assert(preset);
  await presets.createSection({ presetId: preset.id, identifier: "role", name: "Role", content: "You are {{char}}." });
  for (const type of ["character", "chat_history"]) {
    await presets.createSection({
      presetId: preset.id,
      identifier: type,
      name: type,
      isMarker: true,
      markerConfig: { type },
    });
  }
  const chat = await chats.create({
    name: "Gate",
    mode: "roleplay",
    characterIds: [mira.id],
    connectionId: connection.id,
    promptPresetId: preset.id,
  });
  assert(chat);
  await chats.patchMetadata(chat.id, { enableAgents: false, enableTools: false, enableMemoryRecall: false });
  const say = async (role: string, content: string) => {
    const message = await chats.createMessage({
      chatId: chat.id,
      role,
      characterId: role === "assistant" ? mira.id : null,
      content,
    });
    assert(message);
    return message.id;
  };
  const aside = await say("user", "(OOC: this line is hidden from the AI.)");
  await chats.updateMessageExtra(aside, { hiddenFromAI: true });
  await say("user", "We reach the gate.");
  const greet = await say("assistant", "Mira smiles and waves you through.");
  const thank = await say("user", "Thanks, Mira!");
  const nod = await say("assistant", "She nods.");
  const note = await say("system", "Scene note.");
  const rewrite = (messageId: string, body: Record<string, unknown>, answer?: string) =>
    post(`/api/chats/${chat.id}/messages/${messageId}/rewrite`, body, answer);
  let batchId = "";

  await runNamedCases([
    {
      name: "a rewrite gets the card and the history before the message, and becomes the active, marked swipe",
      async run() {
        const response = await rewrite(
          greet,
          { instruction: "Make Mira hostile" },
          "<think>She should refuse.</think>```\nMira scowls and blocks the gate.\n```",
        );
        assert.equal(response.statusCode, 200, response.body);
        const body = response.json();
        batchId = body.batchId;
        assert.ok(batchId, "a new batch is started");
        assert.equal(body.message.content, "Mira scowls and blocks the gate.", "reasoning and the fence are removed");
        const prompt = prompts.at(-1)!;
        assert.ok(prompt.includes("MIRA_CARD"), "the character card is in the prompt");
        assert.ok(prompt.includes("We reach the gate."), "earlier history is in the prompt");
        assert.match(prompt, /Make Mira hostile/);
        assert.match(prompt, /<message_to_rewrite>\nMira smiles and waves you through\.\n<\/message_to_rewrite>/);
        for (const absent of ["Thanks, Mira!", "She nods.", "hidden from the AI"]) {
          assert.ok(!prompt.includes(absent), `the prompt leaves out "${absent}"`);
        }
        const saved = await swipes(greet);
        assert.deepEqual(
          saved.map((swipe) => swipe.content),
          ["Mira smiles and waves you through.", "Mira scowls and blocks the gate."],
        );
        assert.equal(saved[0]!.mark, undefined, "the original is not marked");
        assert.equal(saved[1]!.mark.batchId, batchId);
        assert.equal(saved[1]!.mark.instruction, "Make Mira hostile");
        assert.equal(saved[1]!.mark.previousSwipeIndex, 0);
      },
    },
    {
      name: "the next message joins the batch and reads the earlier message as rewritten; user messages too",
      async run() {
        const response = await rewrite(thank, { instruction: "Make Mira hostile", batchId }, "Fine, we'll go around.");
        assert.equal(response.statusCode, 200, response.body);
        assert.equal(response.json().batchId, batchId);
        const prompt = prompts.at(-1)!;
        assert.ok(prompt.includes("Mira scowls and blocks the gate."), "the earlier rewrite is sent");
        assert.ok(!prompt.includes("Mira smiles"), "the replaced swipe is not sent");
        const saved = await swipes(thank);
        assert.deepEqual(
          saved.map((swipe) => swipe.content),
          ["Thanks, Mira!", "Fine, we'll go around."],
        );
        assert.equal(saved[1]!.mark.batchId, batchId);
      },
    },
    {
      name: "the plan returns the messages the model names, from the visible recent ones",
      async run() {
        const response = await post(
          `/api/chats/${chat.id}/rewrite/plan`,
          { instruction: "Make it rain" },
          '{"messages": [3, 5, 1, 99]}',
        );
        assert.equal(response.statusCode, 200, response.body);
        assert.deepEqual(response.json(), { messageIds: [greet, nod], numbers: [3, 5] });
        const prompt = prompts.at(-1)!;
        assert.ok(prompt.includes("MIRA_CARD"), "the plan reads the chat's reply prompt");
        assert.match(prompt, /#5 Mira: She nods\./);
        assert.match(prompt, /Make it rain/);
        assert.ok(!prompt.includes("#1 "), "a hidden message is not offered");
        assert.ok(!prompt.includes("#6 "), "a system message is not offered");
      },
    },
    {
      name: "undo takes the whole latest batch back, and then there is nothing left to undo",
      async run() {
        const response = await post(`/api/chats/${chat.id}/rewrite/undo`, {});
        assert.equal(response.statusCode, 200, response.body);
        assert.equal(response.json().undone, 2);
        assert.deepEqual(
          (await swipes(greet)).map((swipe) => swipe.content),
          ["Mira smiles and waves you through."],
        );
        assert.equal((await chats.getMessage(thank))?.content, "Thanks, Mira!");
        const again = await post(`/api/chats/${chat.id}/rewrite/undo`, {});
        assert.equal(again.statusCode, 404, again.body);
      },
    },
    {
      name: "undo shows the swipe that was showing before the rewrite",
      async run() {
        await chats.addSwipe(nod, "She nods slowly.", false);
        await chats.setActiveSwipe(nod, 0);
        const response = await rewrite(nod, { instruction: "Shorter" }, "Nod.");
        assert.equal(response.statusCode, 200, response.body);
        assert.equal(response.json().message.activeSwipeIndex, 2);
        const undo = await post(`/api/chats/${chat.id}/rewrite/undo`, { batchId: response.json().batchId });
        assert.equal(undo.statusCode, 200, undo.body);
        const message = await chats.getMessage(nod);
        assert.equal(message?.activeSwipeIndex, 0);
        assert.equal(message?.content, "She nods.");
        assert.deepEqual(
          (await swipes(nod)).map((swipe) => swipe.content),
          ["She nods.", "She nods slowly."],
        );
      },
    },
    {
      name: "a refused request calls no model and changes nothing",
      async run() {
        const other = await chats.create({
          name: "Other",
          mode: "roleplay",
          characterIds: [],
          connectionId: connection.id,
        });
        const talk = await chats.create({
          name: "Talk",
          mode: "conversation",
          characterIds: [],
          connectionId: connection.id,
        });
        assert(other && talk);
        const talkMessage = await chats.createMessage({ chatId: talk.id, role: "assistant", content: "Hi!" });
        assert(talkMessage);
        const before = prompts.length;
        const refusals: Array<[string, string, unknown, number]> = [
          [chat.id, nod, "   ", 400],
          [chat.id, nod, undefined, 400],
          [chat.id, note, "Shorter", 400],
          [other.id, nod, "Shorter", 404],
          [chat.id, "missing-message", "Shorter", 404],
          [talk.id, talkMessage.id, "Shorter", 400],
        ];
        for (const [chatId, messageId, instruction, status] of refusals) {
          const response = await post(`/api/chats/${chatId}/messages/${messageId}/rewrite`, { instruction });
          assert.equal(
            response.statusCode,
            status,
            `${messageId} with ${JSON.stringify(instruction)}: ${response.body}`,
          );
        }
        const plan = await post(`/api/chats/${talk.id}/rewrite/plan`, { instruction: "Shorter" });
        assert.equal(plan.statusCode, 400, plan.body);
        assert.equal(prompts.length, before, "no refused request reached the model");
        assert.equal((await swipes(note)).length, 1);
      },
    },
    {
      name: "an empty answer adds no swipe",
      async run() {
        const count = (await swipes(nod)).length;
        const response = await rewrite(nod, { instruction: "Shorter" }, "  \n ");
        assert.equal(response.statusCode, 502, response.body);
        assert.equal((await swipes(nod)).length, count);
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
