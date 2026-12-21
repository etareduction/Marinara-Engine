// The Lorebook Keeper and swipes: read-behind's "already processed" check is per swipe.
//
// Read-behind reads a settled reply. A reroll leaves that reply as it was, and the keeper already read the swipe it
// shows: reading it again only rewrites its lore. A swipe of that reply the keeper never read still counts as unread.
// How agent lore follows the shown swipe is pinned by lorebook-entry-message-provenance.regression.ts (#9999).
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
const { createChatsStorage } = await import("../../../packages/server/src/services/storage/chats.storage.js");
const { createAgentsStorage } = await import("../../../packages/server/src/services/storage/agents.storage.js");

const db = await getDB();
const chats = createChatsStorage(db);

try {
  const chat = (await chats.create({ name: "Swipe lore", mode: "roleplay", characterIds: [] } as never))!;
  const say = async (role: "user" | "assistant", content: string) =>
    (await chats.createMessage({ chatId: chat.id, role, characterId: null, content } as never))!;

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
