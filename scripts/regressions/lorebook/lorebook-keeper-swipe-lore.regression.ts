// Agent lore follows the swipe that is shown.
//
// The Lorebook Keeper runs after every reply, rerolls included, and attributes its writes to the
// swipe it read. Nothing took a rerolled swipe's writes back, so each reroll was prompted with the
// lore of the swipes it replaced, and its own keeper run merged another block into the same entry:
// a chain of rerolls left one block per swipe, and later replies referred to events no shown reply
// contained. These regressions pin the fix:
//   - a reroll sets the message's agent lore aside before it is prompted: created entries go,
//     updated entries return to their state from before the message's first write, and each
//     entry as the swipe left it is kept on that swipe;
//   - the reroll's own keeper writes land on that base, so a chain of rerolls never stacks;
//   - showing a swipe again puts its lore back (same entry ids), unless someone changed it since;
//   - a reroll that saves nothing gets the shown swipe's lore back;
//   - locked entries and entries a person owns are never touched;
//   - removing a swipe drops its lore and keeps the other swipes' refs pointed at the right swipe;
//   - a second write from the same message keeps the snapshot from before that message, so
//     deleting the message reverts past all of its writes;
//   - read-behind's "already processed" check is per swipe.
//
// Project imports are DYNAMIC, after the env assignments (see the gallery suites for why).
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const dir = mkdtempSync(join(tmpdir(), "marinara-keeper-swipe-lore-"));
process.env.DATA_DIR = dir;
process.env.FILE_STORAGE_DIR = join(dir, "storage");
process.env.NODE_ENV = "test";
process.env.LOG_LEVEL = "silent";

const { getDB, closeDB } = await import("../../../packages/server/src/db/connection.js");
const { eq } = await import("../../../packages/server/src/db/file-query.js");
const { lorebookEntries } = await import("../../../packages/server/src/db/schema/lorebooks.js");
const { createLorebooksStorage } = await import("../../../packages/server/src/services/storage/lorebooks.storage.js");
const { createChatsStorage, readSwipeAgentLore } =
  await import("../../../packages/server/src/services/storage/chats.storage.js");
const { createAgentsStorage } = await import("../../../packages/server/src/services/storage/agents.storage.js");
const { persistLorebookKeeperUpdates } =
  await import("../../../packages/server/src/routes/generate/lorebook-keeper-utils.js");
const { processLorebooks } = await import("../../../packages/server/src/services/lorebook/index.js");

const db = await getDB();
const lorebooks = createLorebooksStorage(db);
const chats = createChatsStorage(db);

try {
  const chat = (await chats.create({ name: "Swipe lore", mode: "roleplay", characterIds: [] } as never))!;
  const say = async (role: "user" | "assistant", content: string) =>
    (await chats.createMessage({ chatId: chat.id, role, characterId: null, content } as never))!;
  const book = (await lorebooks.create({ name: "Keeper notes", chatId: chat.id } as never))!;
  const raw = async (id: string) =>
    (await db.select().from(lorebookEntries).where(eq(lorebookEntries.id, id)))[0] ?? null;
  const byName = async (name: string) =>
    (await lorebooks.listEntries(book.id)).find((entry: { name: string }) => entry.name === name) ?? null;
  const swipeLore = async (messageId: string, index: number) =>
    readSwipeAgentLore((await chats.getSwipes(messageId)).find((swipe: any) => swipe.index === index)?.extra);
  const messageLore = async (messageId: string) => readSwipeAgentLore((await chats.getMessage(messageId))?.extra);
  const prompt = async () => {
    const result = await processLorebooks(
      db,
      [{ role: "user", content: "harbor ferry storm lighthouse lantern" }] as never,
      null,
      { chatId: chat.id, activeLorebookIds: [book.id] },
    );
    return `${result.worldInfoBefore}\n${result.worldInfoAfter}`;
  };

  const earlier = await say("assistant", "The harbor at dusk.");
  await say("user", "Walk down to the water.");
  const reply = await say("assistant", "Swipe 0: a stranger steps off the night ferry.");

  const harbor = (await lorebooks.createEntry({
    lorebookId: book.id,
    name: "Harbor",
    content: "The harbor is quiet.",
    keys: ["harbor"],
    sourceAgentId: "lorebook-keeper",
    sourceMessageRefs: [{ id: earlier.id, swipeIndex: 0 }],
  } as never))!;
  const manual = (await lorebooks.createEntry({
    lorebookId: book.id,
    name: "Manual notes",
    content: "Written by hand about the harbor.",
    keys: ["harbor"],
  } as never))!;
  const locked = (await lorebooks.createEntry({
    lorebookId: book.id,
    name: "Locked lantern",
    content: "The lantern stays lit.",
    keys: ["lantern"],
    locked: true,
    sourceAgentId: "lorebook-keeper",
    sourceMessageRefs: [{ id: reply.id, swipeIndex: 0 }],
  } as never))!;

  // One keeper run on the shown swipe: appends a fact to Harbor and creates an entry of its own.
  const keeper = async (swipeIndex: number, fact: string, created: string) =>
    persistLorebookKeeperUpdates({
      lorebooksStore: lorebooks,
      chatId: chat.id,
      chatName: "Swipe lore",
      preferredTargetLorebookId: book.id,
      writableLorebookIds: [book.id],
      sourceAgentId: "lorebook-keeper",
      sourceMessageRefs: [{ id: reply.id, swipeIndex }],
      updates: [
        { name: "Harbor", newFacts: [fact], keys: ["harbor"] },
        { name: created, content: `${created}: ${fact}`, keys: ["harbor"] },
      ],
    });
  // A reroll as the generate route runs it: set aside, save the new swipe, keeper, settle.
  const reroll = async (content: string, fact: string, created: string) => {
    assert.equal(await chats.detachSwipeAgentLore(reply.id, chat.id), true);
    const swipe = await chats.addSwipe(reply.id, content);
    await keeper(swipe.index, fact, created);
    await chats.settleSwipeAgentLore(reply.id);
    return swipe.index;
  };

  await keeper(0, "A stranger arrived on the night ferry.", "Ferry ledger");
  const ferryLedger = (await byName("Ferry ledger"))!;
  assert.ok(ferryLedger);
  assert.match((await raw(harbor.id))!.content, /stranger/u);
  assert.match(await prompt(), /stranger/u, "baseline: the shown swipe's lore injects");

  // ── a reroll sets swipe 0's lore aside before it is prompted ──
  assert.equal(await chats.detachSwipeAgentLore(reply.id, "another-chat"), false, "only the chat's own message");
  assert.equal(await chats.detachSwipeAgentLore(reply.id, chat.id), true);
  {
    const harborNow = (await raw(harbor.id))!;
    assert.equal(harborNow.content, "The harbor is quiet.", "updated entry back to its pre-message content");
    assert.equal(harborNow.sourceAgentId, "lorebook-keeper");
    assert.deepEqual(JSON.parse(harborNow.sourceMessageRefs), [{ id: earlier.id, swipeIndex: 0 }]);
    assert.equal(await raw(ferryLedger.id), null, "entry the swipe created is removed");
    assert.equal((await raw(locked.id))?.content, "The lantern stays lit.", "locked entry is never touched");
    assert.equal((await raw(manual.id))?.content, "Written by hand about the harbor.");
    const kept = await swipeLore(reply.id, 0);
    assert.deepEqual(kept?.entries.map((entry) => entry.id).sort(), [harbor.id, ferryLedger.id].sort());
    assert.equal(kept?.messageId, reply.id);
    assert.ok(
      kept?.entries.every((entry) => entry.embedding === null),
      "kept entries carry no vectors",
    );
    assert.ok((await messageLore(reply.id))?.entries.length, "the shown swipe's lore is mirrored on the message");
    const injected = await prompt();
    assert.doesNotMatch(injected, /stranger/u, "the reroll is not prompted with the swipe it replaces");
    assert.match(injected, /harbor is quiet/u, "the lore from before the message still injects");
  }
  // ── the reroll's keeper writes on that base, and its settle keeps them ──
  {
    const swipe = await chats.addSwipe(reply.id, "Swipe 1: a storm rolls in.");
    assert.equal(swipe.index, 1);
    assert.ok(await swipeLore(reply.id, 0), "saving the new swipe keeps the old swipe's lore on it");
    assert.equal(await messageLore(reply.id), null, "the new swipe starts without set-aside lore");
    await keeper(1, "A storm closed the harbor.", "Storm log");
    await chats.settleSwipeAgentLore(reply.id);
    const harborNow = (await raw(harbor.id))!;
    assert.match(harborNow.content, /storm/u);
    assert.doesNotMatch(harborNow.content, /stranger/u, "no block from the replaced swipe");
    assert.equal(harborNow.previousContent, "The harbor is quiet.");
    assert.ok(await byName("Storm log"));
    assert.equal(await byName("Ferry ledger"), null);
  }
  // ── a chain of rerolls never stacks ──
  const third = await reroll("Swipe 2: the lighthouse goes dark.", "The lighthouse went dark.", "Lighthouse log");
  assert.equal(third, 2);
  {
    const harborNow = (await raw(harbor.id))!;
    assert.equal(harborNow.content, "The harbor is quiet.\n\n- The lighthouse went dark.");
    assert.equal(harborNow.previousContent, "The harbor is quiet.", "snapshot is the pre-message base");
    assert.deepEqual(JSON.parse(harborNow.sourceMessageRefs), [{ id: reply.id, swipeIndex: 2 }]);
    assert.equal(await byName("Storm log"), null);
    assert.ok(await swipeLore(reply.id, 1));
    const injected = await prompt();
    assert.doesNotMatch(injected, /stranger|storm/u);
    assert.match(injected, /lighthouse went dark/u);
  }

  // ── showing an earlier swipe puts its lore back ──
  await chats.setActiveSwipe(reply.id, 0);
  {
    const harborNow = (await raw(harbor.id))!;
    assert.equal(harborNow.content, "The harbor is quiet.\n\n- A stranger arrived on the night ferry.");
    assert.deepEqual(JSON.parse(harborNow.sourceMessageRefs), [{ id: reply.id, swipeIndex: 0 }]);
    assert.equal(harborNow.previousContent, "The harbor is quiet.");
    assert.ok(await raw(ferryLedger.id), "a removed entry comes back under its own id");
    assert.equal(await byName("Lighthouse log"), null);
    assert.equal(await swipeLore(reply.id, 0), null, "lore that is live again is no longer kept on the swipe");
    assert.equal(await messageLore(reply.id), null);
    assert.ok(await swipeLore(reply.id, 2), "the swipe shown before keeps its lore");
    assert.match(await prompt(), /stranger/u, "the shown swipe's lore injects again");
  }
  await chats.setActiveSwipe(reply.id, 1);
  assert.equal((await raw(harbor.id))!.content, "The harbor is quiet.\n\n- A storm closed the harbor.");
  assert.ok(await byName("Storm log"));
  assert.equal(await raw(ferryLedger.id), null);

  // ── a reroll that saves nothing gets the shown swipe's lore back ──
  await chats.detachSwipeAgentLore(reply.id, chat.id);
  assert.equal((await raw(harbor.id))!.content, "The harbor is quiet.");
  await chats.settleSwipeAgentLore(reply.id);
  assert.equal((await raw(harbor.id))!.content, "The harbor is quiet.\n\n- A storm closed the harbor.");
  assert.deepEqual(JSON.parse((await raw(harbor.id))!.sourceMessageRefs), [{ id: reply.id, swipeIndex: 1 }]);
  assert.equal(await messageLore(reply.id), null);

  // ── an entry someone changed since stays as they left it ──
  await chats.setActiveSwipe(reply.id, 2);
  await lorebooks.updateEntry(harbor.id, { content: "Corrected by hand." } as never);
  await chats.setActiveSwipe(reply.id, 0);
  assert.equal((await raw(harbor.id))!.content, "Corrected by hand.", "a human edit is never overwritten");
  assert.equal((await raw(harbor.id))!.sourceAgentId, null);
  assert.ok(await raw(ferryLedger.id), "the swipe's other lore still comes back");
  assert.equal((await raw(locked.id))?.content, "The lantern stays lit.");

  // ── removing swipes ──
  // A lower swipe goes: the shown swipe's live lore follows its new index.
  await chats.setActiveSwipe(reply.id, 2);
  const lighthouseLog = (await byName("Lighthouse log"))!;
  assert.ok(lighthouseLog);
  await chats.removeSwipe(reply.id, 0);
  assert.equal((await chats.getMessage(reply.id))?.activeSwipeIndex, 1);
  assert.deepEqual(JSON.parse((await raw(lighthouseLog.id))!.sourceMessageRefs), [{ id: reply.id, swipeIndex: 1 }]);
  assert.match(await prompt(), /Lighthouse log/u, "shifted refs still match the shown swipe");
  // The shown swipe goes: its lore goes with it and the swipe shown next gets its own back.
  await chats.removeSwipe(reply.id, 1);
  assert.equal((await chats.getMessage(reply.id))?.activeSwipeIndex, 0);
  assert.equal(await raw(lighthouseLog.id), null, "the removed swipe's lore is removed");
  const stormLog = (await byName("Storm log"))!;
  assert.ok(stormLog, "the swipe shown next gets its lore back");
  assert.deepEqual(stormLog.sourceMessageRefs, [{ id: reply.id, swipeIndex: 0 }], "refs follow the swipe's index");

  // ── a second write from the same message keeps the pre-message snapshot ──
  {
    const user = await say("user", "Check the tide.");
    const answer = await say("assistant", "The tide is turning.");
    const tide = (await lorebooks.createEntry({
      lorebookId: book.id,
      name: "Tide table",
      content: "High tide at dawn.",
      keys: ["tide"],
      sourceAgentId: "lorebook-keeper",
      sourceMessageRefs: [{ id: earlier.id, swipeIndex: 0 }],
    } as never))!;
    await lorebooks.updateEntry(tide.id, {
      content: "High tide at dawn. A tool noted the turn.",
      sourceAgentId: "tool-writer",
      sourceMessageRefs: [
        { id: user.id, swipeIndex: null },
        { id: answer.id, swipeIndex: 0 },
      ],
    } as never);
    await lorebooks.updateEntry(tide.id, {
      content: "High tide at dawn. The keeper noted the turn.",
      sourceAgentId: "lorebook-keeper",
      sourceMessageRefs: [{ id: answer.id, swipeIndex: 0 }],
    } as never);
    assert.equal((await raw(tide.id))!.previousContent, "High tide at dawn.");
    await chats.removeMessage(answer.id);
    const reverted = (await raw(tide.id))!;
    assert.equal(reverted.content, "High tide at dawn.", "deleting the message reverts past all its writes");
    assert.deepEqual(JSON.parse(reverted.sourceMessageRefs), [{ id: earlier.id, swipeIndex: 0 }]);
  }

  // ── read-behind skips a reply only when the keeper read the swipe it shows ──
  {
    const agents = createAgentsStorage(db);
    const target = await say("assistant", "Read-behind target.");
    await agents.saveRun({
      agentConfigId: "lorebook-keeper",
      chatId: chat.id,
      messageId: target.id,
      result: {
        agentId: "lorebook-keeper",
        agentType: "lorebook-keeper",
        type: "lorebook_update",
        data: { updates: [] },
        tokensUsed: 0,
        durationMs: 0,
        success: true,
        error: null,
      } as never,
    });
    assert.equal(await agents.hasSuccessfulRunForMessage("lorebook-keeper", chat.id, target.id, 0), true);
    assert.equal(await agents.hasSuccessfulRunForMessage("lorebook-keeper", chat.id, target.id), true);
    await chats.addSwipe(target.id, "Read-behind target, rerolled.");
    assert.equal(
      await agents.hasSuccessfulRunForMessage("lorebook-keeper", chat.id, target.id, 1),
      false,
      "a swipe the keeper never read is not processed",
    );
  }

  console.log("Lorebook keeper swipe lore regressions passed.");
} finally {
  await closeDB();
  rmSync(dir, { recursive: true, force: true });
}
