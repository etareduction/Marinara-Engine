import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Preparing history saved each 3-message excerpt, embedded it alone and saved it again with its vector. Every save
// rewrote the chat's whole memory table, vectors included (tens of MB in a long chat), so a 77-excerpt scene took five
// minutes. A scene's excerpts are now embedded in one request and saved together with their vectors.
const directory = mkdtempSync(join(tmpdir(), "marinara-excerpt-batch-"));
process.env.DATA_DIR = directory;
process.env.FILE_STORAGE_DIR = join(directory, "storage");
process.env.NODE_ENV = "test";
process.env.LOG_LEVEL = "silent";
process.env.MARINARA_LITE = "true";

type Embedder = "ok" | "reject-marked" | "down";
let embedder: Embedder = "ok";
// Longer than the store's 750 ms save debounce, so a save made before the vector arrives reaches disk on its own.
let embeddingDelayMs = 0;
let beforeExcerptEmbedding: (() => void) | null = null;
const embeddingRequests: string[][] = [];
let summaryRequests = 0;

const server = createServer(async (request, response) => {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(Buffer.from(chunk));
  const body = JSON.parse(Buffer.concat(chunks).toString()) as {
    input?: string | string[];
    messages?: Array<{ content: string }>;
  };
  response.setHeader("Content-Type", "application/json");
  if (request.url?.endsWith("/embeddings")) {
    const input = Array.isArray(body.input) ? body.input : [body.input ?? ""];
    embeddingRequests.push(input);
    if (input.some((text) => text.includes("Message "))) {
      const callback = beforeExcerptEmbedding;
      beforeExcerptEmbedding = null;
      callback?.();
    }
    if (embeddingDelayMs) await new Promise((resolve) => setTimeout(resolve, embeddingDelayMs));
    if (embedder === "down" || (embedder === "reject-marked" && input.some((text) => text.includes("REJECTED")))) {
      response.statusCode = embedder === "down" ? 503 : 400;
      response.end(JSON.stringify({ error: { message: "embedding refused" } }));
      return;
    }
    response.end(
      JSON.stringify({ data: input.map((text, index) => ({ index, embedding: [1, text.length % 7, 0.5] })) }),
    );
    return;
  }
  const messages = body.messages ?? [];
  let content: string;
  if (messages[0]?.content.startsWith("Identify scene transitions")) {
    const source = JSON.parse(messages[1]!.content) as Array<{
      messageId: string;
      messageNumber: number;
      content: string;
    }>;
    const transitions = source.filter((message) => message.content.startsWith("SCENE_CHANGE"));
    content = JSON.stringify(
      messages[0]!.content.includes('"ends"')
        ? { ends: transitions.map((message) => ({ messageNumber: message.messageNumber - 1 })) }
        : { starts: transitions.map((message) => ({ messageId: message.messageId })) },
    );
  } else {
    summaryRequests++;
    content = JSON.stringify({ audience: "all", summary: "Mari and Kaito walked the old road.", title: "Road" });
  }
  response.end(
    JSON.stringify({
      id: "excerpt-batch",
      object: "chat.completion",
      choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
      usage: { prompt_tokens: 100, completion_tokens: 10, total_tokens: 110 },
    }),
  );
});
await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
const address = server.address();
assert(address && typeof address === "object");
const baseUrl = `http://127.0.0.1:${address.port}/v1`;

/** Every write of a chat's memory table file, as the rows it put on disk. */
const memoryWrites: Array<Array<{ id: string; kind: string; sceneId: string; embedding: unknown }>> = [];
const { createFileNativeDB } = await import("../../../packages/server/src/db/file-backed-store.js");
const db = await createFileNativeDB({
  beforeTableWrite: (label, content) => {
    if (label.startsWith("advanced_memory_records/")) memoryWrites.push(JSON.parse(content));
  },
});
const { createChatsStorage } = await import("../../../packages/server/src/services/storage/chats.storage.js");
const { createConnectionsStorage } =
  await import("../../../packages/server/src/services/storage/connections.storage.js");
const { createAdvancedMemoryService } = await import("../../../packages/server/src/services/advanced-memory.js");
const { createConnectionSchema } = await import("../../../packages/shared/src/schemas/connection.schema.ts");
const { DEFAULT_ADVANCED_MEMORY_SETTINGS } = await import("../../../packages/shared/src/types/advanced-memory.ts");
const { advancedMemoryRecords } = await import("../../../packages/server/src/db/schema/advanced-memory.ts");
const { eq } = await import("../../../packages/server/src/db/file-query.js");
const chats = createChatsStorage(db);
const memory = createAdvancedMemoryService(db);
const hasVector = (embedding: unknown) =>
  Array.isArray(embedding) ? embedding.length > 0 : typeof embedding === "string" && embedding.startsWith("[1");

try {
  const connection = await createConnectionsStorage(db).create(
    createConnectionSchema.parse({
      name: "Excerpt batch",
      provider: "openai",
      model: "gpt-4o-mini",
      baseUrl,
      apiKey: "test-key",
      maxContext: 16_384,
      defaultForAgents: true,
      embeddingBaseUrl: baseUrl,
      embeddingModel: "excerpt-batch",
      treatAsLocalEndpoint: true,
    }),
  );
  assert(connection);

  /** A closed scene of `first` messages, then an open one of 3; `marked` messages carry text the embedder may refuse. */
  const createChat = async (name: string, first: number, marked: number[] = []) => {
    const chat = await chats.create({ name, mode: "roleplay", characterIds: [], connectionId: connection.id });
    assert(chat);
    await chats.patchMetadata(chat.id, {
      summaryMaxTokens: 512,
      advancedMemory: {
        ...DEFAULT_ADVANCED_MEMORY_SETTINGS,
        enabled: true,
        decisionEnabled: false,
        maxContextTokens: 16_384,
        summaryBudgetTokens: 512,
      },
    });
    await chats.createMessagesBatch(
      chat.id,
      Array.from({ length: first + 3 }, (_, index) => ({
        role: index % 2 ? ("assistant" as const) : ("user" as const),
        content: `${index === 0 ? "Date: Spring 14\n" : index === first ? "SCENE_CHANGE\nDate: Spring 15\n" : ""}Message ${index}: ${marked.includes(index) ? "REJECTED " : ""}the road goes on.`,
      })),
    );
    return chat.id;
  };
  const excerpts = async (chatId: string) =>
    (await db.select().from(advancedMemoryRecords).where(eq(advancedMemoryRecords.chatId, chatId))).filter(
      (row) => row.kind === "excerpt",
    );

  {
    // 1. A scene's excerpts go to the embedder in one request and reach disk in one write, already with vectors.
    embeddingDelayMs = 900;
    const chatId = await createChat("One write per scene", 12);
    const before = embeddingRequests.length;
    const writesBefore = memoryWrites.length;
    await memory.initialize(chatId);
    await db._fileStore.flush();
    assert.equal((await memory.status(chatId)).job.status, "ready");
    const saved = await excerpts(chatId);
    const scenes = [...new Set(saved.map((row) => row.sceneId))];
    assert.equal(scenes.length, 2, "both scenes are indexed");
    assert.equal(saved.length, 5, "four excerpts for the 12-message scene and one for the open scene");
    for (const row of saved) {
      assert.deepEqual(JSON.parse(row.dependencies), [], "excerpts keep their empty dependencies");
      assert(hasVector(row.embedding), "every excerpt has its vector");
    }
    const sources = await chats.listMessages(chatId);
    const closed = saved.filter((row) => row.sceneId === `scene-${sources[0]!.id}`);
    assert.deepEqual(
      closed.map((row) => JSON.parse(row.messageIds)),
      [0, 3, 6, 9].map((start) => sources.slice(start, start + 3).map((message) => message.id)),
      "excerpts cover the scene three messages at a time, in order",
    );
    const excerptRequests = embeddingRequests
      .slice(before)
      .filter((input) => input.some((t) => t.includes("Message ")));
    assert.deepEqual(
      excerptRequests.map((input) => input.length),
      [4, 1],
      "each scene's excerpts are embedded in a single request",
    );
    const writes = memoryWrites.slice(writesBefore);
    for (const sceneId of scenes) {
      const ids = new Set(saved.filter((row) => row.sceneId === sceneId).map((row) => row.id));
      const first = writes.find((rows) => rows.some((row) => ids.has(row.id)));
      assert(first);
      const written = first.filter((row) => ids.has(row.id));
      assert.equal(written.length, ids.size, `the first write with ${sceneId}'s excerpts holds all of them`);
      assert(
        written.every((row) => hasVector(row.embedding)),
        "excerpts reach disk together with their vectors",
      );
    }
    embeddingDelayMs = 0;
  }

  {
    // 2. A text the embedder refuses fails the batch; each excerpt is then embedded alone, as before.
    embedder = "reject-marked";
    const chatId = await createChat("Refused excerpt", 9, [4]);
    const before = embeddingRequests.length;
    await memory.initialize(chatId);
    assert.equal((await memory.status(chatId)).job.status, "ready");
    const saved = await excerpts(chatId);
    assert.equal(saved.length, 4, "every excerpt is saved");
    const refused = saved.filter((row) => row.content.includes("REJECTED"));
    assert.equal(refused.length, 1);
    assert(!hasVector(refused[0]!.embedding), "the refused excerpt keeps only its text");
    assert(
      saved.filter((row) => row !== refused[0]).every((row) => hasVector(row.embedding)),
      "the other excerpts still get their vectors",
    );
    const excerptRequests = embeddingRequests
      .slice(before)
      .filter((input) => input.some((t) => t.includes("Message ")));
    assert.deepEqual(
      excerptRequests.map((input) => input.length),
      [3, 1, 1, 1, 1],
    );
    embedder = "ok";
  }

  {
    // 3. With the embedder down, preparation still finishes and keeps the excerpts' text.
    embedder = "down";
    const chatId = await createChat("Embedder down", 6);
    await memory.initialize(chatId);
    assert.equal((await memory.status(chatId)).job.status, "ready");
    const saved = await excerpts(chatId);
    assert.equal(saved.length, 3);
    assert(saved.every((row) => !hasVector(row.embedding)));
    embedder = "ok";
    // With Decision mode off, the next run embeds the saved excerpts that lack vectors, in one request.
    const before = embeddingRequests.length;
    await memory.initialize(chatId);
    assert((await excerpts(chatId)).every((row) => hasVector(row.embedding)));
    assert.deepEqual(
      embeddingRequests
        .slice(before)
        .filter((input) => input.some((t) => t.includes("Message ")))
        .map((input) => input.length),
      [2, 1],
    );
  }

  {
    // 4. A stop during the excerpts' request saves none of them; the next run writes them without a new summary.
    const chatId = await createChat("Stopped while indexing", 9);
    const controller = new AbortController();
    beforeExcerptEmbedding = () => controller.abort(new Error("stop while indexing"));
    await assert.rejects(memory.initialize(chatId, { signal: controller.signal }));
    assert.equal((await memory.status(chatId)).job.status, "cancelled");
    assert.equal((await excerpts(chatId)).length, 0, "no excerpt of the stopped scene is saved");
    const summariesBefore = summaryRequests;
    await memory.initialize(chatId);
    assert.equal((await memory.status(chatId)).job.status, "ready");
    assert.equal(summaryRequests, summariesBefore, "the saved summary is not requested again");
    const saved = await excerpts(chatId);
    assert.equal(saved.length, 4);
    assert(saved.every((row) => hasVector(row.embedding)));
  }

  console.info("Advanced Memory excerpt batch: one request and one write per scene, fallbacks and resume passed.");
} finally {
  await db._fileStore.close();
  server.close();
  rmSync(directory, { recursive: true, force: true });
}
