import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

// When the Chat Summary filled most of the cap, a reply after a long message failed with "The latest message cannot
// fit without losing necessary context": the excerpt of the open scene's earlier messages took a third of the room
// left, including the room the latest message needed. The excerpt now gives way, so the latest message stays live.
const directory = mkdtempSync(join(tmpdir(), "marinara-latest-fit-"));
process.env.DATA_DIR = directory;
process.env.FILE_STORAGE_DIR = join(directory, "storage");
process.env.NODE_ENV = "test";
process.env.LOG_LEVEL = "silent";
process.env.MARINARA_LITE = "true";

const { createFileNativeDB } = await import("../../../packages/server/src/db/file-backed-store.js");
const { createChatsStorage } = await import("../../../packages/server/src/services/storage/chats.storage.js");
const { createAdvancedMemoryService } = await import("../../../packages/server/src/services/advanced-memory.js");
const { createChatSummaryEntry, estimateChatSummaryTokens } = await import("../../../packages/shared/dist/index.js");
const db = await createFileNativeDB();
const chats = createChatsStorage(db);
const memory = createAdvancedMemoryService(db);

try {
  const chat = await chats.create({ name: "Long Chat Summary", mode: "roleplay", characterIds: [] });
  assert(chat);
  await chats.createMessagesBatch(chat.id, [
    { role: "user", content: "The first evening." },
    { role: "assistant", content: "The first evening ends." },
    { role: "user", content: "The second evening." },
    { role: "assistant", content: "The second evening ends." },
    { role: "user", content: "The current scene begins.", extra: { isConversationStart: true } },
    { role: "assistant", content: "An earlier reply in this scene. ".repeat(60) },
    { role: "user", content: "A short answer." },
    // The latest message is the character's own long reply, as when the user asks for another reply without writing.
    { role: "assistant", content: "The long latest reply. ".repeat(90) },
  ]);
  const messages = await chats.listMessages(chat.id);
  const latest = messages.at(-1)!;
  await chats.patchMetadata(chat.id, {
    enableAgents: false,
    advancedMemory: { enabled: true },
    advancedMemoryState: { status: "ready", stage: "ready" },
    summaryEntries: [
      createChatSummaryEntry({
        id: "story-so-far",
        content: "Something happened on an earlier evening. ".repeat(600),
        enabled: true,
        origin: "automated",
        sourceMode: "range",
        messageIds: messages.slice(0, 4).map((message) => message.id),
        messageCount: 4,
        rangeStartIndex: 1,
        rangeEndIndex: 4,
      }),
    ],
  });
  const prepare = (budgetTokens: number) =>
    memory.prepare({ chatId: chat.id, messages, audienceCharacterIds: [], budgetTokens, readOnly: true });

  const roomy = await prepare(1_000_000);
  assert.deepEqual(
    roomy.messageIds,
    messages.slice(4).map((message) => message.id),
    "with room, the whole open scene stays live",
  );
  assert(roomy.chatSummary);
  const summaryTokens = estimateChatSummaryTokens(roomy.chatSummary);
  // About what the latest message takes in the history: its text, a label and the per-message allowance.
  const latestTokens = estimateChatSummaryTokens(latest.content) + 24;
  // prepare keeps 192 tokens for labels, so its own budget is 192 under budgetTokens.
  for (const [label, room, summaryCut] of [
    ["the Chat Summary has to be cut", -1000, true],
    ["the Chat Summary fits with a little room", latestTokens + 100, false],
  ] as const) {
    const budgetTokens = 192 + summaryTokens + room;
    const prepared = await prepare(budgetTokens);
    assert.equal(prepared.messageIds.at(-1), latest.id, `${label}: the latest message stays live`);
    assert(prepared.receipt.reasons.includes("open-scene-prefix-excerpts"), `${label}: earlier messages are excerpted`);
    assert(prepared.currentSceneSummary, `${label}: the excerpt of earlier messages is kept`);
    assert.equal(
      prepared.receipt.reasons.includes("constant-summary-excerpts-until-background-combine"),
      summaryCut,
      `${label}: the Chat Summary is cut only when it doesn't fit`,
    );
    if (!summaryCut) assert.equal(prepared.chatSummary, roomy.chatSummary, `${label}: the Chat Summary stays whole`);
    assert(prepared.receipt.estimatedTokensAfter <= budgetTokens, `${label}: the prepared context fits its budget`);
  }
} finally {
  rmSync(directory, { recursive: true, force: true });
}
