// The routes behind /rewrite, run through the real reply prompt (POST /api/generate/dryRun) against a fake
// OpenAI-compatible model. A rewrite is one model call: the prompt holds the character card and the history before
// the first message in scope, the messages in scope come once, in the task, and every changed message the answer
// returns becomes an active swipe of one batch. Answers cut off by their room, messages left out or returned
// unchanged, and refused requests save nothing for those messages. Undo takes a batch back without ever removing
// another swipe or a rewrite edited since. Uses a fresh database in a temporary folder.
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
const { chatMessageRewriteRoutes, estimateAnswerTokens, redoRanges } =
  await import("../../../packages/server/src/routes/chat-message-rewrite.routes.js");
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

/** Every request the model received (its messages joined, and its output room), and the answers it gives, in order. */
const requests: Array<{ prompt: string; maxTokens: number | undefined }> = [];
const answers: string[] = [];
const model = createServer(async (request, response) => {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(Buffer.from(chunk));
  const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as {
    stream?: boolean;
    max_tokens?: number;
    max_completion_tokens?: number;
    messages: Array<{ content: unknown }>;
  };
  requests.push({
    prompt: body.messages
      .map((message) => (typeof message.content === "string" ? message.content : JSON.stringify(message.content)))
      .join("\n"),
    maxTokens: body.max_tokens ?? body.max_completion_tokens,
  });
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
const blocks = (...rewrites: Array<[number, string]>) =>
  rewrites.map(([number, text]) => `<rewrite number="${number}">\n${text}\n</rewrite>`).join("\n");
const swipes = async (messageId: string) =>
  (await chats.getSwipes(messageId))
    .sort((a: { index: number }, b: { index: number }) => a.index - b.index)
    .map((swipe: { content: string; extra?: unknown }) => ({
      content: swipe.content,
      mark: (typeof swipe.extra === "string" ? JSON.parse(swipe.extra) : (swipe.extra ?? {})).modelRewrite,
    }));
/** What the user sees and keeps: the shown swipe and text, and every swipe's text in order. */
const state = async (messageId: string) => {
  const message = await chats.getMessage(messageId);
  assert(message);
  return {
    shown: message.activeSwipeIndex,
    text: message.content,
    swipes: (await swipes(messageId)).map((swipe) => swipe.content),
  };
};
const count = (text: string, part: string) => text.split(part).length - 1;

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

  /** A chat of its own with these messages; returns the chat and the message ids in order. */
  const buildChat = async (lines: Array<[string, string]>, mode = "roleplay", connectionId = connection.id) => {
    const chat = await chats.create({
      name: "Rewrite case",
      mode,
      characterIds: [mira.id],
      connectionId,
      promptPresetId: preset.id,
    });
    assert(chat);
    await chats.patchMetadata(chat.id, { enableAgents: false, enableTools: false, enableMemoryRecall: false });
    const ids: string[] = [];
    for (const [role, content] of lines) {
      const message = await chats.createMessage({
        chatId: chat.id,
        role,
        characterId: role === "assistant" ? mira.id : null,
        content,
      });
      assert(message);
      ids.push(message.id);
    }
    return { chatId: chat.id, ids };
  };
  /** Messages 1 to 6: a hidden aside, then the gate scene, then a system note. */
  const gateChat = async () => {
    const built = await buildChat([
      ["user", "(OOC: this line is hidden from the AI.)"],
      ["user", "We reach the gate."],
      ["assistant", "Mira smiles and waves you through."],
      ["user", "Thanks, Mira!"],
      ["assistant", "She nods."],
      ["system", "Scene note."],
    ]);
    await chats.updateMessageExtra(built.ids[0]!, { hiddenFromAI: true });
    return built;
  };
  const rewrite = (chatId: string, target: Record<string, unknown>, answer?: string) =>
    post(`/api/chats/${chatId}/rewrite`, { instruction: "Make Mira hostile", target }, answer);

  /** For the undo cases: a chat ending in a reply, and a one-message rewrite of any message in it. */
  const newChat = async () => {
    const { chatId, ids } = await buildChat([
      ["user", "We reach the gate."],
      ["assistant", "Mira waves you through."],
    ]);
    return { chatId, messageId: ids[1]! };
  };
  const numberOf = async (chatId: string, messageId: string) =>
    (await chats.listMessages(chatId)).findIndex((row) => row.id === messageId) + 1;
  const rewriteIn = async (chatId: string, messageId: string, text: string) => {
    const number = await numberOf(chatId, messageId);
    const response = await rewrite(chatId, { kind: "range", start: number, end: number }, blocks([number, text]));
    assert.equal(response.statusCode, 200, response.body);
    assert.equal(response.json().rewritten.length, 1, response.body);
    return response.json().batchId as string;
  };
  const undoIn = (chatId: string, batch?: string) =>
    post(`/api/chats/${chatId}/rewrite/undo`, batch ? { batchId: batch } : {});
  const numbers = (body: { rewritten: Array<{ number: number }> }) => body.rewritten.map((entry) => entry.number);

  await runNamedCases([
    {
      name: "one model call rewrites a counted range: card, history before it, each message once, one batch",
      async run() {
        const { chatId, ids } = await gateChat();
        const before = requests.length;
        const response = await rewrite(
          chatId,
          { kind: "last", count: 2 },
          `<think>Both turn cold.</think>${blocks([4, "Fine. Go around, then."], [5, "```\nShe glares and bars the way.\n```"])}`,
        );
        assert.equal(response.statusCode, 200, response.body);
        assert.equal(requests.length, before + 1, "the whole rewrite is one request");
        const { prompt, maxTokens } = requests.at(-1)!;
        assert.ok(prompt.includes("MIRA_CARD"), "the character card is in the prompt");
        assert.ok(prompt.includes("Mira smiles and waves you through."), "the history before the range is sent");
        assert.match(prompt, /<message number="4" speaker="User" rewrite="yes">\nThanks, Mira!\n<\/message>/);
        assert.match(prompt, /<message number="5" speaker="Mira" rewrite="yes">\nShe nods\.\n<\/message>/);
        assert.equal(count(prompt, "Thanks, Mira!"), 1, "a message in scope is sent once, not also in the history");
        assert.equal(count(prompt, "She nods."), 1);
        assert.ok(!prompt.includes("hidden from the AI"), "a hidden message is not sent");
        assert.ok(!prompt.includes("Scene note."), "a system message is not offered");
        assert.match(prompt, /Make Mira hostile/);
        assert.ok((maxTokens ?? 0) >= 1024, `the answer gets room for every message (${maxTokens})`);
        const body = response.json();
        assert.deepEqual(numbers(body), [4, 5]);
        assert.deepEqual([body.unchanged, body.missing, body.cutOff], [[], [], []]);
        assert.ok(body.batchId);
        assert.deepEqual(await state(ids[3]!), {
          shown: 1,
          text: "Fine. Go around, then.",
          swipes: ["Thanks, Mira!", "Fine. Go around, then."],
        });
        const nod = await swipes(ids[4]!);
        assert.deepEqual(
          nod.map((swipe) => swipe.content),
          ["She nods.", "She glares and bars the way."],
          "reasoning and a fence inside a block are removed",
        );
        assert.equal(nod[0]!.mark, undefined, "the original is not marked");
        assert.equal(nod[1]!.mark.batchId, body.batchId);
        assert.equal(nod[1]!.mark.instruction, "Make Mira hostile");
        assert.equal((await swipes(ids[3]!))[1]!.mark.batchId, body.batchId, "both swipes share one batch");
      },
    },
    {
      name: "a ranged rewrite shows a few later messages as context only, and only the range changes",
      async run() {
        const { chatId, ids } = await gateChat();
        const response = await rewrite(
          chatId,
          { kind: "range", start: 3, end: 3 },
          blocks([3, "Mira scowls and blocks the gate."], [4, "Not asked for."]),
        );
        assert.equal(response.statusCode, 200, response.body);
        const { prompt } = requests.at(-1)!;
        assert.match(prompt, /<message number="3" speaker="Mira" rewrite="yes">/);
        assert.match(prompt, /<message number="4" speaker="User" rewrite="no">\nThanks, Mira!/);
        assert.match(prompt, /<message number="5" speaker="Mira" rewrite="no">/);
        assert.deepEqual(numbers(response.json()), [3]);
        assert.deepEqual((await state(ids[3]!)).swipes, ["Thanks, Mira!"], "a context message is never rewritten");
      },
    },
    {
      name: "with no count the same call chooses, and nothing outside the candidates is saved",
      async run() {
        const { chatId, ids } = await gateChat();
        const before = requests.length;
        const response = await rewrite(
          chatId,
          { kind: "auto" },
          blocks([3, "Mira scowls."], [5, "She glares."], [1, "Hidden one."], [99, "No such message."]),
        );
        assert.equal(response.statusCode, 200, response.body);
        assert.equal(requests.length, before + 1, "choosing and rewriting is one request");
        const { prompt } = requests.at(-1)!;
        assert.match(prompt, /Decide which of them have to change/);
        assert.match(prompt, /<message number="2" speaker="User" rewrite="yes">/);
        assert.deepEqual(numbers(response.json()), [3, 5]);
        assert.deepEqual((await state(ids[0]!)).swipes, ["(OOC: this line is hidden from the AI.)"]);
        const none = await rewrite(chatId, { kind: "auto" }, "<no_changes/>");
        assert.equal(none.statusCode, 200, none.body);
        assert.deepEqual([none.json().batchId, none.json().rewritten], [null, []]);
      },
    },
    {
      name: "an answer cut off by its room saves the finished messages and names the rest",
      async run() {
        const { chatId, ids } = await gateChat();
        const response = await rewrite(
          chatId,
          { kind: "last", count: 2 },
          `${blocks([4, "Fine. Go around, then."])}\n<rewrite number="5">\nShe glares and`,
        );
        assert.equal(response.statusCode, 200, response.body);
        const body = response.json();
        assert.deepEqual(numbers(body), [4]);
        assert.deepEqual(body.cutOff, [5]);
        assert.deepEqual(body.missing, []);
        assert.deepEqual(body.redo, [[5, 5]], "the follow-up range covers only what was not rewritten");
        assert.deepEqual((await state(ids[4]!)).swipes, ["She nods."], "a cut-off block is never saved");
      },
    },
    {
      name: "a message left out or returned unchanged stays as it was",
      async run() {
        const { chatId, ids } = await gateChat();
        const response = await rewrite(chatId, { kind: "last", count: 2 }, blocks([4, "Thanks, Mira!"]));
        assert.equal(response.statusCode, 200, response.body);
        assert.deepEqual(response.json(), {
          batchId: null,
          rewritten: [],
          unchanged: [4],
          missing: [5],
          cutOff: [],
          redo: [[5, 5]],
        });
        assert.deepEqual((await state(ids[3]!)).swipes, ["Thanks, Mira!"]);
        assert.deepEqual((await state(ids[4]!)).swipes, ["She nods."]);
      },
    },
    {
      name: "the answer gets room for every message, more for other alphabets, and more again when the model reasons",
      async run() {
        assert.ok(
          estimateAnswerTokens("Привет, как дела? ".repeat(50)) > estimateAnswerTokens("Privet, kak dela? ".repeat(50)),
          "Cyrillic text is counted as more tokens than the same length of Latin text",
        );
        assert.deepEqual(
          redoRanges(
            [4, 5, 6, 8, 9].map((number) => ({ number })),
            new Set([5, 6, 9]),
          ),
          [
            [5, 6],
            [9, 9],
          ],
          "a rewritten message splits the follow-up ranges",
        );
        // Long replies, so the rewrite's own room is bigger than the chat's 4,096-token reply budget.
        const long: Array<[string, string]> = Array.from({ length: 4 }, (_, index) => [
          index % 2 ? "assistant" : "user",
          `Scene ${index + 1}. ${"Mira watches the gate and the road beyond it. ".repeat(80)}`,
        ]);
        // A wide context, so fitting the prompt never has to shrink the room asked for.
        const wide = await createConnectionsStorage(db).create({
          name: "Wide fixture",
          provider: "custom",
          model: "fixture",
          apiKey: "fixture",
          baseUrl: `http://127.0.0.1:${address.port}/v1`,
          maxContext: 400_000,
        });
        assert(wide);
        const plain = await buildChat(long, "roleplay", wide.id);
        const reasoning = await buildChat(long, "roleplay", wide.id);
        await chats.patchMetadata(plain.chatId, { chatParameters: { reasoningEffort: null } });
        await chats.patchMetadata(reasoning.chatId, { chatParameters: { reasoningEffort: "high" } });
        const room = async (chatId: string) => {
          const response = await rewrite(chatId, { kind: "last", count: 4 }, blocks([1, "Scene one, shorter."]));
          assert.equal(response.statusCode, 200, response.body);
          return requests.at(-1)!.maxTokens ?? 0;
        };
        const without = await room(plain.chatId);
        const withReasoning = await room(reasoning.chatId);
        assert.ok(without > 4096, `the answer gets room for all four long messages (${without})`);
        assert.equal(withReasoning, without * 4, "high effort adds three times the answer room for reasoning");
      },
    },
    {
      name: "a refused request calls no model and changes nothing",
      async run() {
        const { chatId } = await gateChat();
        const talk = await buildChat([["assistant", "Hi!"]], "conversation");
        const long = await buildChat(
          Array.from({ length: 52 }, (_, index): [string, string] => [
            index % 2 ? "assistant" : "user",
            `Line ${index + 1}.`,
          ]),
        );
        const before = requests.length;
        const refusals: Array<[string, Record<string, unknown>, number, Record<string, unknown>?]> = [
          [chatId, { instruction: "   ", target: { kind: "auto" } }, 400],
          [chatId, { instruction: "Shorter" }, 400],
          [chatId, { instruction: "Shorter", target: { kind: "last", count: 0 } }, 400],
          [
            chatId,
            { instruction: "Shorter", target: { kind: "range", start: 4, end: 9 } },
            400,
            { outOfRange: 9, total: 6 },
          ],
          [chatId, { instruction: "Shorter", target: { kind: "range", start: 6, end: 6 } }, 400, { empty: true }],
          [long.chatId, { instruction: "Shorter", target: { kind: "range", start: 1, end: 52 } }, 400, { max: 50 }],
          [talk.chatId, { instruction: "Shorter", target: { kind: "auto" } }, 400],
          ["missing-chat", { instruction: "Shorter", target: { kind: "auto" } }, 404],
        ];
        for (const [id, payload, status, expected] of refusals) {
          const response = await post(`/api/chats/${id}/rewrite`, payload);
          assert.equal(response.statusCode, status, `${JSON.stringify(payload)}: ${response.body}`);
          for (const [key, value] of Object.entries(expected ?? {})) assert.equal(response.json()[key], value, key);
        }
        assert.equal(requests.length, before, "no refused request reached the model");
      },
    },
    {
      name: "undo takes the whole latest batch back, and then there is nothing left to undo",
      async run() {
        const { chatId, ids } = await gateChat();
        const response = await rewrite(
          chatId,
          { kind: "last", count: 2 },
          blocks([4, "Go around."], [5, "She glares."]),
        );
        assert.equal(response.statusCode, 200, response.body);
        const undo = await undoIn(chatId);
        assert.equal(undo.statusCode, 200, undo.body);
        assert.equal(undo.json().undone, 2);
        assert.deepEqual(await state(ids[3]!), { shown: 0, text: "Thanks, Mira!", swipes: ["Thanks, Mira!"] });
        assert.deepEqual(await state(ids[4]!), { shown: 0, text: "She nods.", swipes: ["She nods."] });
        assert.equal((await undoIn(chatId)).statusCode, 404);
      },
    },
    {
      name: "undo shows the swipe that was showing before the rewrite",
      async run() {
        const { chatId, messageId } = await newChat();
        await chats.addSwipe(messageId, "Mira nods you through.", false);
        await chats.setActiveSwipe(messageId, 0);
        const batch = await rewriteIn(chatId, messageId, "Mira blocks the gate.");
        assert.equal((await chats.getMessage(messageId))?.activeSwipeIndex, 2);
        const undo = await undoIn(chatId, batch);
        assert.equal(undo.json().undone, 1, undo.body);
        assert.deepEqual(await state(messageId), {
          shown: 0,
          text: "Mira waves you through.",
          swipes: ["Mira waves you through.", "Mira nods you through."],
        });
      },
    },
    {
      name: "a regenerate after the rewrite stays, and stays shown, when the rewrite is undone",
      async run() {
        const { chatId, messageId } = await newChat();
        const batch = await rewriteIn(chatId, messageId, "Mira blocks the gate.");
        answers.push("Mira shrugs and steps aside.");
        const regenerate = await app.inject({
          method: "POST",
          url: "/api/generate/",
          payload: { chatId, regenerateMessageId: messageId },
        });
        assert.equal(regenerate.statusCode, 200, regenerate.body);
        assert.ok(!regenerate.body.includes('"type":"error"'), regenerate.body);
        const regenerated = (await swipes(messageId)).at(-1)!;
        assert.equal(regenerated.content, "Mira shrugs and steps aside.");
        assert.equal(regenerated.mark, undefined, "a regenerated swipe is not marked as a rewrite");
        const undo = await undoIn(chatId, batch);
        assert.equal(undo.statusCode, 200, undo.body);
        assert.equal(undo.json().undone, 1);
        assert.deepEqual(await state(messageId), {
          shown: 1,
          text: "Mira shrugs and steps aside.",
          swipes: ["Mira waves you through.", "Mira shrugs and steps aside."],
        });
      },
    },
    {
      name: "an edited or continued rewrite is kept, and the next undo moves on to the batch before",
      async run() {
        const { chatId, messageId } = await newChat();
        const older = await chats.createMessage({ chatId, role: "user", content: "Let us in." });
        assert(older);
        await rewriteIn(chatId, older.id, "Let us in, now.");
        const newer = await rewriteIn(chatId, messageId, "Mira blocks the gate.");
        // An edit and a continue both rewrite the shown text through updateMessageContent.
        await chats.updateMessageContent(messageId, "Mira blocks the gate. She draws her sword.");
        const first = await undoIn(chatId);
        assert.equal(first.statusCode, 200, first.body);
        assert.equal(first.json().batchId, newer);
        assert.deepEqual(first.json().kept, { edited: 1, onlySwipe: 0 });
        assert.equal(first.json().undone, 0);
        assert.deepEqual(await state(messageId), {
          shown: 1,
          text: "Mira blocks the gate. She draws her sword.",
          swipes: ["Mira waves you through.", "Mira blocks the gate. She draws her sword."],
        });
        assert.equal((await swipes(messageId))[1]!.mark.kept, true);
        const second = await undoIn(chatId);
        assert.equal(second.statusCode, 200, second.body);
        assert.equal(second.json().undone, 1, "the older batch is taken back next");
        assert.deepEqual((await state(older.id)).swipes, ["Let us in."]);
        assert.equal((await undoIn(chatId)).statusCode, 404, "a kept rewrite is not offered again");
      },
    },
    {
      name: "an edit made on another swipe after the rewrite survives the undo",
      async run() {
        const { chatId, messageId } = await newChat();
        const batch = await rewriteIn(chatId, messageId, "Mira blocks the gate.");
        await chats.setActiveSwipe(messageId, 0);
        await chats.updateMessageContent(messageId, "Mira waves you through, smiling.");
        const undo = await undoIn(chatId, batch);
        assert.equal(undo.json().undone, 1, undo.body);
        assert.deepEqual(await state(messageId), {
          shown: 0,
          text: "Mira waves you through, smiling.",
          swipes: ["Mira waves you through, smiling."],
        });
      },
    },
    {
      name: "a rewrite left as the message's only swipe is kept",
      async run() {
        const { chatId, messageId } = await newChat();
        const batch = await rewriteIn(chatId, messageId, "Mira blocks the gate.");
        await chats.removeSwipe(messageId, 0);
        const undo = await undoIn(chatId, batch);
        assert.equal(undo.statusCode, 200, undo.body);
        assert.deepEqual(undo.json().kept, { edited: 0, onlySwipe: 1 });
        assert.deepEqual(await state(messageId), {
          shown: 0,
          text: "Mira blocks the gate.",
          swipes: ["Mira blocks the gate."],
        });
      },
    },
    {
      name: "with the earlier swipe deleted after the rewrite, undo removes only the rewrite",
      async run() {
        const { chatId, messageId } = await newChat();
        await chats.addSwipe(messageId, "Mira nods you through.", false);
        const batch = await rewriteIn(chatId, messageId, "Mira blocks the gate.");
        await chats.removeSwipe(messageId, 1);
        const undo = await undoIn(chatId, batch);
        assert.equal(undo.json().undone, 1, undo.body);
        assert.deepEqual(await state(messageId), {
          shown: 0,
          text: "Mira waves you through.",
          swipes: ["Mira waves you through."],
        });
      },
    },
    {
      name: "two rewrites of one message can be undone in either order",
      async run() {
        const { chatId, messageId } = await newChat();
        await chats.addSwipe(messageId, "Mira nods you through.", false);
        await chats.setActiveSwipe(messageId, 0);
        const first = await rewriteIn(chatId, messageId, "Mira frowns at you.");
        const second = await rewriteIn(chatId, messageId, "Mira blocks the gate.");
        const older = await undoIn(chatId, first);
        assert.equal(older.json().undone, 1, older.body);
        assert.deepEqual(await state(messageId), {
          shown: 2,
          text: "Mira blocks the gate.",
          swipes: ["Mira waves you through.", "Mira nods you through.", "Mira blocks the gate."],
        });
        const newer = await undoIn(chatId, second);
        assert.equal(newer.json().undone, 1, newer.body);
        const after = await state(messageId);
        assert.deepEqual(after.swipes, ["Mira waves you through.", "Mira nods you through."]);
        assert.equal(after.text, after.swipes[after.shown ?? 0], "the shown text is one of the swipes kept");
      },
    },
    {
      name: "two undos sent at once take the batch back once and remove nothing else",
      async run() {
        const { chatId, messageId } = await newChat();
        await chats.addSwipe(messageId, "Mira nods you through.", false);
        await chats.setActiveSwipe(messageId, 0);
        const second = await chats.createMessage({ chatId, role: "user", content: "Let us in." });
        assert(second);
        const response = await rewrite(
          chatId,
          { kind: "range", start: 2, end: 3 },
          blocks([2, "Mira blocks the gate."], [3, "Let us in, now."]),
        );
        assert.equal(response.json().rewritten.length, 2, response.body);
        const batch = response.json().batchId;
        const results = await Promise.all([undoIn(chatId, batch), undoIn(chatId, batch)]);
        const undone = results.reduce((sum, result) => sum + (result.statusCode === 200 ? result.json().undone : 0), 0);
        assert.equal(undone, 2, results.map((result) => result.body).join(" | "));
        assert.deepEqual(await state(messageId), {
          shown: 0,
          text: "Mira waves you through.",
          swipes: ["Mira waves you through.", "Mira nods you through."],
        });
        assert.deepEqual((await state(second.id)).swipes, ["Let us in."]);
      },
    },
    {
      name: "a rewrite saved without a text hash is kept rather than guessed",
      async run() {
        const { chatId, messageId } = await newChat();
        const batch = await rewriteIn(chatId, messageId, "Mira blocks the gate.");
        const { contentHash: _dropped, ...legacy } = (await swipes(messageId))[1]!.mark;
        await chats.updateMessageExtraForSwipe(messageId, 1, { modelRewrite: legacy });
        const undo = await undoIn(chatId, batch);
        assert.deepEqual(undo.json().kept, { edited: 1, onlySwipe: 0 }, undo.body);
        assert.deepEqual((await state(messageId)).swipes, ["Mira waves you through.", "Mira blocks the gate."]);
      },
    },
    {
      name: "removing a swipe by its row id leaves a different swipe at that index alone",
      async run() {
        const { messageId } = await newChat();
        await chats.addSwipe(messageId, "Mira nods you through.", false);
        const [first, second] = (await chats.getSwipes(messageId)) as Array<{ id: string; index: number }>;
        assert(first && second);
        assert.equal(await chats.removeSwipe(messageId, 1, first.id), null, "the row at index 1 is not the one named");
        assert.deepEqual((await state(messageId)).swipes, ["Mira waves you through.", "Mira nods you through."]);
        assert.ok(await chats.removeSwipe(messageId, 1, second.id), "the named row is removed");
        assert.deepEqual((await state(messageId)).swipes, ["Mira waves you through."]);
      },
    },
  ]);
} finally {
  await app.close();
  await new Promise((resolve) => model.close(resolve));
  await closeDB();
  rmSync(dataDir, { recursive: true, force: true });
}
