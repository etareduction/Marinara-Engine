// Lorebook Keeper's updates: approval text when entry content has Markdown headings, merging an update into an
// entry, and custom lorebook writers working from a stable earlier reply. Also an update's order, a stop during
// saving, and routing an update to a named book.
import assert from "node:assert/strict";
import {
  formatLorebookWriteApprovalText,
  parseLorebookWriteApprovalText,
} from "../../../packages/server/src/routes/generate/agent-write-approval.js";
import {
  buildHistoricalLorebookKeeperContext,
  customAgentUsesLorebookReadBehind,
  customLorebookReadBehindRunKey,
  getCustomLorebookReadBehindMessages,
  getLorebookKeeperAutomaticTarget,
  getLorebookKeeperReadBehindBatch,
  MAX_LATER_CONTEXT_REPLIES,
  mergeLorebookKeeperUpdateContent,
  persistLorebookKeeperUpdates,
  readLorebookKeeperUpdateOrder,
  resolveLorebookKeeperTarget,
  tryClaimCustomLorebookReadBehindRun,
} from "../../../packages/server/src/routes/generate/lorebook-keeper-utils.js";
import { executeAgent } from "../../../packages/server/src/services/agents/agent-executor.js";
import {
  makeCapturingProvider,
  makeRegressionAgentConfig,
  makeRegressionAgentContext,
} from "../fixtures/prompt-helpers.js";

// Issue #4135 — Markdown headings inside Lorebook Keeper content are content,
// not approval-entry delimiters.
{
  const markdownContent = [
    "# About Bob",
    "## Personality",
    "Bob likes to fish.",
    "### Fishing Info",
    "Keys: fishing, river",
    "Tag: hobby",
    "These are literal lines in the entry content.",
    "Bob hates to eat fish.",
  ].join("\n");
  const approvalText = formatLorebookWriteApprovalText([
    {
      name: "Bob",
      keys: ["Bob"],
      tag: "people",
      content: markdownContent,
    },
  ]);
  assert.match(approvalText, /^<!-- marinara:lorebook-entry:v1 -->\r?\n### Bob\r?\nKeys: Bob\r?\nTag: people/u);
  assert.deepEqual(parseLorebookWriteApprovalText(approvalText), [
    {
      action: "append",
      name: "Bob",
      keys: ["Bob"],
      tag: "people",
      content: markdownContent,
    },
  ]);
  assert.deepEqual(
    parseLorebookWriteApprovalText("### Legacy Entry\nKeys: legacy\nTag:\n\nLegacy approval text."),
    [
      {
        action: "append",
        name: "Legacy Entry",
        keys: ["legacy"],
        tag: "",
        content: "Legacy approval text.",
      },
    ],
    "Unmarked approval text created before the delimiter fix must remain editable",
  );
  assert.deepEqual(
    parseLorebookWriteApprovalText(
      [
        "### Legacy Marker Content",
        "Keys: legacy",
        "Tag:",
        "",
        "Keep <!-- marinara:lorebook-entry:v1 --> as literal inline content.",
      ].join("\n"),
    ),
    [
      {
        action: "append",
        name: "Legacy Marker Content",
        keys: ["legacy"],
        tag: "",
        content: "Keep <!-- marinara:lorebook-entry:v1 --> as literal inline content.",
      },
    ],
    "An inline delimiter mention must not switch legacy approval text into explicit mode",
  );
}
assert.equal(
  mergeLorebookKeeperUpdateContent({
    existingContent: "Old timeline that must be replaced.",
    replacementContent: "Corrected timeline.",
    newFacts: [],
  }),
  "Corrected timeline.",
  "Lorebook Keeper updates must replace an existing body instead of stacking another copy",
);
assert.equal(
  mergeLorebookKeeperUpdateContent({
    existingContent: "Stable scene state.",
    replacementContent: "",
    newFacts: ["A new clue appeared."],
  }),
  "Stable scene state.\n\n- A new clue appeared.",
  "Fact-only Lorebook Keeper updates must preserve the current body",
);
// Issue #5191 — custom lorebook writers can process a stable historical reply.
{
  const messages = [
    { id: "user-1", role: "user", content: "First turn" },
    { id: "assistant-1", role: "assistant", content: "First reply" },
    { id: "user-2", role: "user", content: "Second turn" },
    { id: "assistant-2", role: "assistant", content: "Second reply" },
    { id: "user-3", role: "user", content: "Newest turn" },
  ];
  assert.equal(getCustomLorebookReadBehindMessages({ lorebookReadBehindMessages: "2" }), 2);
  assert.equal(getCustomLorebookReadBehindMessages({ lorebookReadBehindMessages: 101 }), 100);
  assert.equal(
    customAgentUsesLorebookReadBehind({
      phase: "post_processing",
      isCustomAgent: true,
      settings: {
        resultType: "lorebook_update",
        lorebookReadBehindMessages: 1,
        customCapabilities: { create_lorebooks: true },
        customAgentPermissionsExplicit: true,
      },
    }),
    true,
    "create-only lorebook update agents must support Read Behind",
  );
  assert.equal(
    customAgentUsesLorebookReadBehind({
      phase: "post_processing",
      isCustomAgent: true,
      settings: {
        lorebookWriteEnabled: true,
        lorebookReadBehindMessages: 1,
        customCapabilities: { edit_lorebooks: true },
        customAgentPermissionsExplicit: true,
      },
    }),
    true,
    "custom lorebook entry writers must support Read Behind",
  );
  const activeRuns = new Set<string>();
  const runKey = customLorebookReadBehindRunKey("chat-1", "agent-1", "assistant-1");
  assert.equal(tryClaimCustomLorebookReadBehindRun(activeRuns, runKey), true);
  assert.equal(
    tryClaimCustomLorebookReadBehindRun(activeRuns, runKey),
    false,
    "an in-flight historical message must only be claimed once",
  );
  activeRuns.delete(runKey);
  assert.equal(tryClaimCustomLorebookReadBehindRun(activeRuns, runKey), true);
  const target = getLorebookKeeperAutomaticTarget(messages, 1);
  assert.equal(target?.id, "assistant-2");
  const context = buildHistoricalLorebookKeeperContext(
    {
      chatId: "chat-1",
      chatMode: "roleplay",
      recentMessages: [],
      mainResponse: "Newest reply",
      gameState: null,
      characters: [],
      persona: null,
      memory: {},
      writableLorebookIds: ["lorebook-1"],
      chatSummary: null,
      authorNotes: null,
      activatedLorebookEntries: [],
    },
    messages,
    target!.id,
  );
  assert.equal(context?.mainResponse, "Second reply");
  assert.deepEqual(
    context?.recentMessages.map((message) => message.content),
    ["First turn", "First reply", "Second turn"],
  );
  assert.deepEqual(
    context?.laterMessages?.map((message) => message.content),
    ["Newest turn"],
    "a read-behind run sees what came after its reply",
  );
  const twoBack = buildHistoricalLorebookKeeperContext(
    context!,
    messages,
    getLorebookKeeperAutomaticTarget(messages, 2)!.id,
  );
  assert.equal(twoBack?.mainResponse, "First reply");
  assert.deepEqual(
    twoBack?.laterMessages?.map((message) => message.content),
    ["Second turn", "Second reply", "Newest turn"],
  );

  // A retry on an old reply can have the whole chat after it; only the first replies after it come along.
  const longChat = [
    { id: "old", role: "assistant", content: "Old reply" },
    ...Array.from({ length: MAX_LATER_CONTEXT_REPLIES + 3 }, (_, index) => [
      { id: `u-${index}`, role: "user", content: `Turn ${index}` },
      { id: `a-${index}`, role: "assistant", content: `Reply ${index}` },
    ]).flat(),
  ];
  const capped = buildHistoricalLorebookKeeperContext(context!, longChat, "old")!;
  assert.equal(
    capped.laterMessages?.filter((message) => message.role === "assistant").length,
    MAX_LATER_CONTEXT_REPLIES,
  );
  assert.equal(capped.laterMessages?.at(-1)?.content, `Reply ${MAX_LATER_CONTEXT_REPLIES - 1}`);

  // The keeper's prompt carries the later messages after its reply, marked as context.
  const capture = makeCapturingProvider('{"updates":[]}');
  await executeAgent(
    makeRegressionAgentConfig({
      type: "lorebook-keeper",
      name: "Lorebook Keeper",
      promptTemplate: "Record what the reply establishes.",
      settings: { resultType: "lorebook_update" },
    }) as any,
    makeRegressionAgentContext({ ...twoBack!, wrapFormat: "markdown", streaming: false }),
    capture.provider as any,
    "regression-model",
  );
  const prompt = capture.calls[0]!.map((message: { content: string }) => message.content).join("\n");
  assert.match(prompt, /<assistant_response>\nFirst reply\n<\/assistant_response>\n\n<later_messages>/u);
  assert.match(prompt, /<message role="assistant">\nSecond reply\n<\/message>/u);
  assert.match(prompt, /<message role="user">\nNewest turn\n<\/message>\n<\/later_messages>/u);

  const latestCapture = makeCapturingProvider('{"updates":[]}');
  await executeAgent(
    makeRegressionAgentConfig({
      type: "lorebook-keeper",
      name: "Lorebook Keeper",
      promptTemplate: "Record what the reply establishes.",
      settings: { resultType: "lorebook_update" },
    }) as any,
    makeRegressionAgentContext({ mainResponse: "Newest reply" }),
    latestCapture.provider as any,
    "regression-model",
  );
  assert.doesNotMatch(
    latestCapture.calls[0]!.map((message: { content: string }) => message.content).join("\n"),
    /<later_messages>/u,
    "a run on the newest reply has nothing after it",
  );
  assert.doesNotMatch(prompt, /<messages_to_record>/u, "a run that reads one reply has no batch");

  // Read-behind batches: once a run interval's worth of messages has reached the read-behind distance, one run
  // reads all of them, so a keeper that runs every N messages still reads every reply once.
  const batchChat = Array.from({ length: 8 }, (_, index) => [
    { id: `bu-${index}`, role: "user", content: `Batch turn ${index}` },
    { id: `ba-${index}`, role: "assistant", content: `Batch reply ${index}` },
  ]).flat();
  const batch = getLorebookKeeperReadBehindBatch(batchChat, 2, ["ba-0", "ba-2"], 8)!;
  assert.equal(batch.target.id, "ba-6");
  assert.equal(batch.due, true);
  assert.deepEqual(
    batch.messages.map((message) => message.id),
    ["bu-3", "ba-3", "bu-4", "ba-4", "bu-5", "ba-5", "bu-6", "ba-6"],
  );
  assert.equal(getLorebookKeeperReadBehindBatch(batchChat, 2, ["ba-3"], 8)!.due, false, "6 of 8 messages: not yet");
  assert.equal(getLorebookKeeperReadBehindBatch(batchChat, 2, ["ba-6"], 8)!.due, false, "the target was read");
  assert.equal(
    getLorebookKeeperReadBehindBatch(batchChat, 2, ["ba-7"], 8)!.due,
    false,
    "after switching read-behind on, the keeper waits until its target passes the reply it last read",
  );
  assert.deepEqual(
    getLorebookKeeperReadBehindBatch(batchChat, 2, ["deleted-reply"], 4)!.messages.map((message) => message.id),
    ["bu-5", "ba-5", "bu-6", "ba-6"],
    "with no read reply left in the chat, a run reads one interval",
  );
  assert.deepEqual(
    getLorebookKeeperReadBehindBatch(batchChat, 2, ["ba-5"], 1)!.messages.map((message) => message.id),
    ["bu-6", "ba-6"],
  );

  const batchContext = buildHistoricalLorebookKeeperContext(
    context!,
    batchChat,
    batch.target.id,
    batch.messages[0]!.id,
  )!;
  assert.equal(batchContext.mainResponse, "Batch reply 6");
  assert.deepEqual(
    batchContext.batchMessages?.map((message) => message.content),
    ["Batch turn 3", "Batch reply 3", "Batch turn 4", "Batch reply 4", "Batch turn 5", "Batch reply 5", "Batch turn 6"],
  );
  assert.equal(batchContext.recentMessages.at(-1)?.content, "Batch reply 2");
  assert.deepEqual(
    batchContext.laterMessages?.map((message) => message.content),
    ["Batch turn 7", "Batch reply 7"],
  );

  const batchCapture = makeCapturingProvider('{"updates":[]}');
  await executeAgent(
    makeRegressionAgentConfig({
      type: "lorebook-keeper",
      name: "Lorebook Keeper",
      promptTemplate: "Record what the reply establishes.",
      settings: { resultType: "lorebook_update" },
    }) as any,
    makeRegressionAgentContext({ ...batchContext, wrapFormat: "markdown", streaming: false }),
    batchCapture.provider as any,
    "regression-model",
  );
  const batchPrompt = batchCapture.calls[0]!.map((message: { content: string }) => message.content).join("\n");
  assert.match(batchPrompt, /<messages_to_record>\n[^\n]+\n<message role="user">\nBatch turn 3\n<\/message>/u);
  assert.match(
    batchPrompt,
    /<message role="user">\nBatch turn 6\n<\/message>\n<\/messages_to_record>\n\n<assistant_response>\nBatch reply 6\n<\/assistant_response>/u,
  );
  assert.match(batchPrompt, /how the messages_to_record and the assistant_response turned out/u);
}

// #5225: an update's whole-number order survives automatic and approval-gated writes, a stop during saving writes nothing, and updates route to a named book or a naming-scheme alias.
{
  assert.equal(readLorebookKeeperUpdateOrder({ order: 200 }), 200);
  assert.equal(readLorebookKeeperUpdateOrder({ entry: { order: -10 } }), -10);
  assert.equal(readLorebookKeeperUpdateOrder({ order: "200" }), undefined);
  assert.equal(readLorebookKeeperUpdateOrder({ order: 1.5 }), undefined);
  assert.equal(readLorebookKeeperUpdateOrder({ order: Number.MAX_SAFE_INTEGER + 1 }), undefined);

  const approvalText = formatLorebookWriteApprovalText([
    {
      name: "Ordered Memory",
      keys: ["memory"],
      tag: "event",
      targetLorebook: "world",
      order: 200,
      content: "A durable memory.",
    },
  ]);
  assert.match(approvalText, /\nOrder: 200\n/u);
  assert.match(approvalText, /\nLorebook: world\n/u);
  assert.deepEqual(parseLorebookWriteApprovalText(approvalText), [
    {
      action: "append",
      name: "Ordered Memory",
      keys: ["memory"],
      tag: "event",
      targetLorebook: "world",
      order: 200,
      content: "A durable memory.",
    },
  ]);
  assert.equal(
    parseLorebookWriteApprovalText(
      ["### Signed Order", "Keys: signed", "Tag:", "Order: +200", "", "Keep the sign."].join("\n"),
    )[0]?.order,
    200,
    "Approval edits must accept an explicit leading plus sign on integer orders",
  );

  const updatedEntries: Array<{ id: string; changes: Record<string, unknown> }> = [];
  const createdEntries: Array<Record<string, unknown>> = [];
  const lorebooksStore = {
    withActiveSwipes: async <T>(entries: T[]) => entries,
    readAgentLoreSwipeStates: async () => new Map(),
    listEntries: async () => [
      {
        id: "existing-entry",
        name: "Existing Memory",
        content: "Existing fact.",
        keys: ["existing"],
        tag: "event",
        locked: false,
        order: 100,
      },
    ],
    updateEntry: async (id: string, changes: Record<string, unknown>) => {
      updatedEntries.push({ id, changes });
      return { id, name: "Existing Memory", ...changes };
    },
    createEntry: async (input: Record<string, unknown>) => {
      createdEntries.push(input);
      return { id: `created-${createdEntries.length}`, ...input };
    },
  };
  const revectorizedIds: string[] = [];
  await persistLorebookKeeperUpdates({
    lorebooksStore: lorebooksStore as any,
    chatId: "chat-5225",
    chatName: "Order proof",
    preferredTargetLorebookId: "lorebook-5225",
    writableLorebookIds: ["lorebook-5225"],
    updates: [
      { entryName: "Existing Memory", newFacts: ["New fact."], order: 200 },
      { entryName: "New Memory", content: "Created fact.", order: 300 },
      { entryName: "Default Memory", content: "Uses storage default.", order: "400" },
    ],
    revectorizeEntry: async (entry) => {
      revectorizedIds.push(entry.id);
      if (entry.id === "created-1") throw new Error("embedding provider down");
    },
  });
  assert.equal(updatedEntries[0]?.id, "existing-entry");
  assert.equal(updatedEntries[0]?.changes.order, 200);
  assert.equal(createdEntries[0]?.order, 300);
  assert.equal(Object.hasOwn(createdEntries[1] ?? {}, "order"), false);
  assert.deepEqual(
    revectorizedIds,
    ["existing-entry", "created-1", "created-2"],
    "new entries are embedded like updated ones, and one failed embedding does not stop the rest",
  );

  const cancelledPersistence = new AbortController();
  let cancelledEntryWrites = 0;
  await assert.rejects(
    persistLorebookKeeperUpdates({
      lorebooksStore: {
        withActiveSwipes: async <T>(entries: T[]) => entries,
        readAgentLoreSwipeStates: async () => new Map(),
        listEntries: async () => {
          cancelledPersistence.abort();
          return [];
        },
        createEntry: async () => {
          cancelledEntryWrites += 1;
          return null;
        },
      } as any,
      chatId: "chat-cancelled",
      chatName: "Cancelled proof",
      preferredTargetLorebookId: "book-cancelled",
      writableLorebookIds: ["book-cancelled"],
      updates: [{ entryName: "Must not persist", content: "Cancelled fact." }],
      signal: cancelledPersistence.signal,
    }),
    /aborted/iu,
  );
  assert.equal(cancelledEntryWrites, 0, "Cancellation after an awaited read must stop the following lorebook write");

  const routedEntries: Array<Record<string, unknown>> = [];
  const createdBooks: Array<Record<string, unknown>> = [];
  const routedBooks: Array<Record<string, unknown>> = [{ id: "book-world", name: "My World — World Lore" }];
  const routedStore = {
    list: async () => routedBooks,
    create: async (input: Record<string, unknown>) => {
      createdBooks.push(input);
      const created = { id: "book-scene", ...input };
      routedBooks.push(created);
      return created;
    },
    withActiveSwipes: async <T>(entries: T[]) => entries,
    readAgentLoreSwipeStates: async () => new Map(),
    listEntries: async () => [],
    createEntry: async (input: Record<string, unknown>) => {
      routedEntries.push(input);
      return { id: `routed-${routedEntries.length}`, ...input };
    },
    updateEntry: async () => null,
  };
  await persistLorebookKeeperUpdates({
    lorebooksStore: routedStore as any,
    chatId: "chat-439",
    chatName: "Campaign",
    preferredTargetLorebookId: "book-world",
    writableLorebookIds: ["book-world"],
    writableLorebooks: [{ id: "book-world", name: "My World — World Lore" }],
    lorebookNamingScheme: { scene: "[WorldName] — Scene Log" },
    worldName: "Campaign",
    updates: [
      { targetLorebook: "My World — World Lore", entryName: "Magic", content: "World fact." },
      { targetLorebook: "scene", entryName: "Tavern", content: "Scene fact." },
      { entryName: "Fallback", content: "Default-book fact." },
    ],
  });
  assert.deepEqual(
    routedEntries.map((entry) => entry.lorebookId),
    ["book-world", "book-scene", "book-world"],
    "exact names and aliases route independently while omitted targets retain the default book",
  );
  assert.equal(createdBooks[0]?.name, "Campaign — Scene Log", "a missing configured alias creates its named book");
  assert.equal(createdBooks[0]?.chatId, "chat-439", "auto-created routing books link to the active chat");
  const nextRunTarget = await resolveLorebookKeeperTarget({
    lorebooksStore: routedStore as any,
    chatId: "chat-439",
    characterIds: [],
    activeLorebookIds: [],
    preferredTargetLorebookId: "book-world",
  });
  assert.ok(
    nextRunTarget.writableLorebookIds.includes("book-scene"),
    "a routing book created for one run must remain writable on the next run instead of being duplicated",
  );
}
