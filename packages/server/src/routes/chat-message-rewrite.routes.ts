// ──────────────────────────────────────────────
// Rewrite Roleplay messages with an instruction
// ──────────────────────────────────────────────
// `/rewrite` in the composer drives these routes. A whole rewrite is one request to the chat's model, made with the
// prompt a normal reply gets (POST /api/generate/dryRun: preset, cards, persona, lorebooks, summary, trackers and the
// chat's own settings). The history stops before the first message in scope; those messages follow in a task, and
// the model answers with every changed message at once, so the rewrites are one continuous revision. With no count or
// range it also chooses which messages change. Each rewrite is saved as a new swipe marked with its batch, so the
// original stays one swipe back and the batch can be undone at once.
import { createHash } from "node:crypto";
import { extractLeadingThinkingBlocks } from "@marinara-engine/shared";
import type { FastifyInstance, FastifyReply } from "fastify";
import { z } from "zod";
import { logDebugOverride, logger } from "../lib/logger.js";
import { resolveChatUserIdentity } from "../services/chat-user-identity.js";
import { parseExtra } from "../services/generation/prompt-attachments.js";
import { createCharactersStorage } from "../services/storage/characters.storage.js";
import { createChatsStorage } from "../services/storage/chats.storage.js";
import { newId } from "../utils/id-generator.js";
import { notFound } from "../utils/not-found.js";
import { readPersonaSnapshotName, resolveCharacterNameMap } from "./generate/generate-route-utils.js";
import { forwardDryRun } from "./generate/prompt-preview.js";

const targetSchema = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("auto") }),
  z.object({ kind: z.literal("last"), count: z.number().int().min(1) }),
  z.object({ kind: z.literal("range"), start: z.number().int().min(1), end: z.number().int().min(1) }),
]);
const rewriteSchema = z.object({
  instruction: z.string().trim().min(1).max(4000),
  target: targetSchema,
  /** The UI debug mode: logs the task added to the prompt even when the log level hides debug lines. */
  debugMode: z.boolean().optional(),
});
const undoSchema = z.object({ batchId: z.string().trim().min(1).max(100).optional() });

const REWRITABLE_ROLES = new Set(["user", "assistant", "narrator"]);
/** The most messages one /rewrite takes, counted or ranged. */
export const MAX_REWRITE_MESSAGES = 50;
/** How many recent messages the model may choose from when /rewrite is given no count or range. */
export const REWRITE_AUTO_CANDIDATES = 30;
/** Later messages shown after a ranged rewrite as context, so its end still fits what follows. */
const FOLLOWING_CONTEXT_MESSAGES = 5;
/** Visible answer room: the text in scope, with room to grow, plus each message's block tags and a margin. */
const ANSWER_GROWTH = 1.25;
const ANSWER_TOKENS_PER_BLOCK = 40;
const ANSWER_TOKENS_EXTRA = 1024;
const ANSWER_TOKENS_CAP = 32_000;

/**
 * A rough count of the tokens it takes to write `text` back: about 3 characters a token for Latin script, 2 for
 * other alphabets such as Cyrillic or Greek, and 1 for Chinese, Japanese and Korean. Generous on purpose: running
 * out of room loses the rest of the answer, while unused room costs nothing.
 */
export function estimateAnswerTokens(text: string): number {
  let tokens = 0;
  for (const character of text) {
    const codePoint = character.codePointAt(0)!;
    tokens += codePoint < 0x0250 ? 1 / 3 : codePoint >= 0x2e80 ? 1 : 1 / 2;
  }
  return tokens;
}

/** The room to ask for the visible answer of a rewrite of these messages. */
export function rewriteAnswerTokens(scope: ReadonlyArray<{ content: string }>): number {
  const text = scope.reduce((sum, message) => sum + estimateAnswerTokens(message.content), 0);
  return Math.min(
    ANSWER_TOKENS_CAP,
    Math.ceil(text * ANSWER_GROWTH + scope.length * ANSWER_TOKENS_PER_BLOCK + ANSWER_TOKENS_EXTRA),
  );
}

/** Runs of consecutive messages in scope that were not rewritten, as [first, last] message numbers. */
export function redoRanges(
  scope: ReadonlyArray<{ number: number }>,
  notDone: ReadonlySet<number>,
): Array<[number, number]> {
  const ranges: Array<[number, number]> = [];
  let previousNotDone = false;
  for (const { number } of scope) {
    if (!notDone.has(number)) {
      previousNotDone = false;
      continue;
    }
    if (previousNotDone) ranges.at(-1)![1] = number;
    else ranges.push([number, number]);
    previousNotDone = true;
  }
  return ranges;
}

/** What a rewritten swipe records in its extra, so the swipe can be recognized and its batch undone. */
export interface ModelRewriteMark {
  batchId: string;
  instruction: string;
  /** The swipe that was showing before the rewrite, which undo shows again: its row id, and its index then. */
  previousSwipeId?: string;
  previousSwipeIndex: number;
  /** The rewrite's text as saved. Undo removes the swipe only while its text is still exactly this. */
  contentHash?: string;
  /** Undo found the swipe edited, or the message's only swipe, and kept it. Later undos pass it by. */
  kept?: true;
  rewrittenAt: string;
}

export function hashRewriteContent(content: string): string {
  return createHash("sha256").update(content, "utf8").digest("hex");
}

function readModelRewriteMark(extra: unknown): ModelRewriteMark | null {
  const mark = parseExtra(extra).modelRewrite;
  if (!mark || typeof mark !== "object" || Array.isArray(mark)) return null;
  const fields = mark as Record<string, unknown>;
  if (typeof fields.batchId !== "string" || typeof fields.rewrittenAt !== "string") return null;
  return {
    batchId: fields.batchId,
    instruction: typeof fields.instruction === "string" ? fields.instruction : "",
    ...(typeof fields.previousSwipeId === "string" ? { previousSwipeId: fields.previousSwipeId } : {}),
    previousSwipeIndex: typeof fields.previousSwipeIndex === "number" ? fields.previousSwipeIndex : 0,
    ...(typeof fields.contentHash === "string" ? { contentHash: fields.contentHash } : {}),
    ...(fields.kept === true ? { kept: true as const } : {}),
    rewrittenAt: fields.rewrittenAt,
  };
}

type ScopeMessage = {
  id: string;
  number: number;
  role: string;
  content: string;
  characterId?: string | null;
  extra?: unknown;
};

/**
 * The messages a rewrite works on, in chat order: `scope` holds the ones it may change (all of them must change for a
 * count or range; the model chooses for `auto`), `following` a few later ones shown as context only. Numbers are the
 * chat's message numbers, as /goto and /hide use them.
 */
export function selectRewriteScope(
  messages: ReadonlyArray<Omit<ScopeMessage, "number">>,
  target: z.infer<typeof targetSchema>,
): { scope: ScopeMessage[]; following: ScopeMessage[]; chooses: boolean } | { outOfRange: number } | { tooMany: true } {
  const numbered = messages.map((message, index) => ({ ...message, number: index + 1 }));
  const rewritable = numbered.filter(
    (message) =>
      REWRITABLE_ROLES.has(message.role) && message.content.trim() && parseExtra(message.extra).hiddenFromAI !== true,
  );
  if (target.kind === "auto") {
    return { scope: rewritable.slice(-REWRITE_AUTO_CANDIDATES), following: [], chooses: true };
  }
  if (target.kind === "range" && Math.max(target.start, target.end) > messages.length) {
    return { outOfRange: Math.max(target.start, target.end) };
  }
  const scope =
    target.kind === "last"
      ? rewritable.slice(-target.count)
      : rewritable.filter(
          (message) =>
            message.number >= Math.min(target.start, target.end) &&
            message.number <= Math.max(target.start, target.end),
        );
  if (scope.length > MAX_REWRITE_MESSAGES) return { tooMany: true };
  const last = scope.at(-1)?.number ?? Infinity;
  const following = rewritable.filter((message) => message.number > last).slice(0, FOLLOWING_CONTEXT_MESSAGES);
  return { scope, following, chooses: false };
}

const escapeBlock = (text: string) => text.replace(/<\/(message|rewrite)>/gi, "</$1 >");

/** The task that turns the next reply into the whole rewrite. It goes in last, as the generation guide. */
export function buildRewriteTask(input: {
  instruction: string;
  scope: ReadonlyArray<ScopeMessage & { speaker: string }>;
  following: ReadonlyArray<ScopeMessage & { speaker: string }>;
  chooses: boolean;
}): string {
  const block = (message: ScopeMessage & { speaker: string }, rewrite: boolean) =>
    `<message number="${message.number}" speaker="${message.speaker.replace(/["<>\r\n]+/g, " ")}" rewrite="${rewrite ? "yes" : "no"}">\n${escapeBlock(message.content)}\n</message>`;
  return [
    "This turn is not a new reply. The user wants part of the story rewritten so that it follows this instruction:",
    input.instruction,
    "",
    "The messages of that part follow, numbered as in the chat, in order; the story before them is the chat above.",
    input.chooses
      ? "Decide which of them have to change to follow the instruction: the ones it is about, and later ones that would contradict them otherwise. Leave the others out of your answer."
      : 'Rewrite every message marked rewrite="yes". Messages marked rewrite="no" are context only: do not rewrite them.',
    "Write the rewrites as one continuous revision: each rewritten message must fit the rewritten messages before it, the story before this part, and the messages you leave as they are. Keep each message's speaker, point of view, tense and formatting; change what the instruction asks for and whatever has to change with it, and keep everything else. Do not add, merge or split messages.",
    "Answer with only the rewritten messages, each in full, in order, each in its own block:",
    '<rewrite number="12">',
    "the whole new text of message 12",
    "</rewrite>",
    ...(input.chooses ? ["If no message needs to change, answer with only <no_changes/>."] : []),
    "",
    "<messages>",
    ...input.scope.map((message) => block(message, true)),
    ...input.following.map((message) => block(message, false)),
    "</messages>",
  ].join("\n");
}

/** The model's answer without leading reasoning, a code fence, or a block wrapped around all of it. */
export function cleanRewrittenMessage(text: string): string {
  let cleaned = text.trim();
  const fence = cleaned.match(/^```[a-zA-Z0-9_-]*\r?\n([\s\S]*?)\r?\n?```$/);
  if (fence) cleaned = fence[1]!.trim();
  return cleaned;
}

/**
 * The rewritten messages in the model's answer, by message number. A block the answer cut off (no closing tag, as
 * when it ran out of room) is reported in `cutOff` and never used.
 */
export function parseRewriteBlocks(text: string): { rewrites: Map<number, string>; cutOff: number[] } {
  const answer = extractLeadingThinkingBlocks(text).content;
  const rewrites = new Map<number, string>();
  const closed = /<rewrite\s+number="(\d+)"\s*>([\s\S]*?)<\/rewrite>/gi;
  let end = 0;
  for (const match of answer.matchAll(closed)) {
    rewrites.set(Number(match[1]), cleanRewrittenMessage(match[2]!));
    end = match.index! + match[0].length;
  }
  const open = /<rewrite\s+number="(\d+)"\s*>/gi;
  open.lastIndex = end;
  const cutOff: number[] = [];
  for (let match = open.exec(answer); match; match = open.exec(answer)) cutOff.push(Number(match[1]));
  return { rewrites, cutOff };
}

/** Pass on a failed dryRun hop's own error, as a 4xx it chose or else a 502. */
function sendDryRunFailure(reply: FastifyReply, response: { statusCode: number; body: string }, fallback: string) {
  let error = fallback;
  try {
    const body = JSON.parse(response.body) as { error?: unknown };
    if (typeof body.error === "string" && body.error) error = body.error;
  } catch {
    // Keep the fallback.
  }
  const status = response.statusCode >= 400 && response.statusCode < 500 ? response.statusCode : 502;
  return reply.status(status).send({ error });
}

export async function chatMessageRewriteRoutes(app: FastifyInstance) {
  const chats = createChatsStorage(app.db);
  const characters = createCharactersStorage(app.db);
  type Chat = NonNullable<Awaited<ReturnType<typeof chats.getById>>>;

  /** The chat when /rewrite can work on it. Otherwise the reply is already sent and this returns null. */
  const loadRoleplayChat = async (chatId: string, reply: FastifyReply): Promise<Chat | null> => {
    const chat = await chats.getById(chatId);
    if (!chat) {
      notFound(reply, "Chat not found");
      return null;
    }
    if (chat.mode !== "roleplay") {
      reply.status(400).send({ error: "/rewrite works in Roleplay chats" });
      return null;
    }
    return chat;
  };

  /** Speaker names as the prompt shows them: the persona for user messages, otherwise the message's character. */
  const speakerNames = async (chat: Chat, rows: ReadonlyArray<{ characterId?: string | null }>) => {
    const characterIds = [...new Set(rows.flatMap((row) => (row.characterId ? [row.characterId] : [])))];
    const [characterNames, persona] = await Promise.all([
      resolveCharacterNameMap(characterIds, (id) => characters.getById(id)),
      resolveChatUserIdentity(characters, chat),
    ]);
    return (row: { role: string; characterId?: string | null; extra?: unknown }) =>
      row.role === "user"
        ? (readPersonaSnapshotName(row.extra) ?? persona?.name ?? "User")
        : ((row.characterId ? characterNames.get(row.characterId) : undefined) ?? "Narrator");
  };

  /**
   * POST /api/chats/:chatId/rewrite
   * Rewrites the messages a target covers with one request to the chat's model and saves each changed message as a
   * new active swipe, all marked with one batch. Reports what was rewritten, left unchanged, left out by the model,
   * or cut off when the answer ran out of room. A client that disconnects (Stop) cancels the request; then nothing is
   * saved.
   */
  app.post<{ Params: { chatId: string } }>("/:chatId/rewrite", async (req, reply) => {
    const parsed = rewriteSchema.safeParse(req.body ?? {});
    if (!parsed.success) {
      return reply.status(400).send({ error: "An instruction of 1 to 4000 characters and a target are required" });
    }
    const { instruction, target, debugMode = false } = parsed.data;
    const { chatId } = req.params;
    const chat = await loadRoleplayChat(chatId, reply);
    if (!chat) return reply;

    const all = await chats.listMessages(chatId);
    const selection = selectRewriteScope(all, target);
    if ("outOfRange" in selection) {
      return reply
        .status(400)
        .send({ error: "Message out of range", outOfRange: selection.outOfRange, total: all.length });
    }
    if ("tooMany" in selection) {
      return reply
        .status(400)
        .send({ error: `/rewrite takes up to ${MAX_REWRITE_MESSAGES} messages`, max: MAX_REWRITE_MESSAGES });
    }
    const { scope, following, chooses } = selection;
    if (scope.length === 0)
      return reply.status(400).send({ error: "There are no messages to rewrite there", empty: true });

    const speakerOf = await speakerNames(chat, [...scope, ...following]);
    const withSpeaker = (message: ScopeMessage) => ({ ...message, speaker: speakerOf(message) });
    const task = buildRewriteTask({
      instruction,
      scope: scope.map(withSpeaker),
      following: following.map(withSpeaker),
      chooses,
    });
    logDebugOverride(debugMode, "[debug/rewrite] task added to the reply prompt of chat %s:\n%s", chatId, task);
    // Room for the visible answer; dryRun adds room for reasoning on top when the request reasons.
    const minOutputTokens = rewriteAnswerTokens(scope);

    // Stop on the client closes this request; the dryRun hop is then aborted by its run id.
    const runId = newId();
    let finished = false;
    const onClose = () => {
      if (finished) return;
      void forwardDryRun(app, req, { runId, chatId }, "/api/generate/dryRun/abort").catch((error) =>
        logger.warn(error, "[rewrite] Could not cancel the rewrite of chat %s", chatId),
      );
    };
    reply.raw.once("close", onClose);
    let response: Awaited<ReturnType<typeof forwardDryRun>>;
    try {
      // The prompt a reply would get just before the first message in scope, with the task last.
      response = await forwardDryRun(app, req, {
        chatId,
        regenerateMessageId: scope[0]!.id,
        generationGuide: task,
        minOutputTokens,
        runId,
        streaming: false,
        injectLorebook: true,
        injectTrackers: true,
        injectChatSummary: true,
      });
    } finally {
      finished = true;
      reply.raw.off("close", onClose);
    }
    if (response.statusCode !== 200) {
      logger.warn("[rewrite] The reply prompt run failed for chat %s (%d)", chatId, response.statusCode);
      return sendDryRunFailure(reply, response, "The rewrite could not be generated");
    }
    const result = response.json<{ content?: unknown; aborted?: unknown }>();
    if (result.aborted === true) return reply.status(409).send({ error: "The rewrite was stopped", aborted: true });
    const answer = typeof result.content === "string" ? result.content : "";
    logDebugOverride(debugMode, "[debug/rewrite] answer for chat %s:\n%s", chatId, answer);

    const { rewrites, cutOff } = parseRewriteBlocks(answer);
    const batchId = newId();
    const rewritten: Array<{ messageId: string; number: number }> = [];
    const unchanged: number[] = [];
    const missing: number[] = [];
    for (const message of scope) {
      const text = rewrites.get(message.number);
      if (text === undefined) {
        if (!chooses && !cutOff.includes(message.number)) missing.push(message.number);
        continue;
      }
      if (!text || text === message.content.trim()) {
        unchanged.push(message.number);
        continue;
      }
      await saveRewrite(message.id, text, { batchId, instruction });
      rewritten.push({ messageId: message.id, number: message.number });
    }
    const inScope = new Set(scope.map((message) => message.number));
    const cutOffInScope = cutOff.filter((number) => inScope.has(number));
    return {
      batchId: rewritten.length > 0 ? batchId : null,
      rewritten,
      unchanged,
      missing,
      cutOff: cutOffInScope,
      // The ranges a follow-up /rewrite would take to finish the job, without touching what was rewritten.
      redo: redoRanges(scope, new Set([...missing, ...cutOffInScope])),
    };
  });

  /** Adds `text` as the message's new shown swipe, marked so undo can recognize it and take it back safely. */
  const saveRewrite = async (messageId: string, text: string, batch: { batchId: string; instruction: string }) => {
    const message = await chats.getMessage(messageId);
    const previousSwipeIndex = message?.activeSwipeIndex ?? 0;
    const previousSwipe = ((await chats.getSwipes(messageId)) as Array<{ id: string; index: number }>).find(
      (swipe) => swipe.index === previousSwipeIndex,
    );
    const created = await chats.addSwipe(messageId, text, false);
    // addSwipe can reshape a user message's text (typed commands), so the hash is of the text it saved.
    const saved = await chats.getMessage(messageId);
    const mark: ModelRewriteMark = {
      ...batch,
      ...(previousSwipe ? { previousSwipeId: previousSwipe.id } : {}),
      previousSwipeIndex,
      contentHash: hashRewriteContent(saved?.content ?? text),
      rewrittenAt: new Date().toISOString(),
    };
    await chats.updateMessageExtraForSwipe(messageId, created.index, { modelRewrite: mark });
  };

  /**
   * POST /api/chats/:chatId/rewrite/undo
   * Takes back one rewrite batch: the newest one that still has swipes to take back, unless `batchId` names one.
   * For each of its swipes, the message first shows again the swipe it showed before the rewrite (when the rewrite
   * is showing), then the rewrite's swipe is removed. Nothing else is removed. A rewrite whose text changed since
   * (an edit, a continue) or that is its message's only swipe stays, marked as kept, and is counted in `kept`.
   */
  app.post<{ Params: { chatId: string } }>("/:chatId/rewrite/undo", async (req, reply) => {
    const parsed = undoSchema.safeParse(req.body ?? {});
    if (!parsed.success) return reply.status(400).send({ error: "Invalid batch id" });
    const { chatId } = req.params;
    if (!(await chats.getById(chatId))) return notFound(reply, "Chat not found");

    type SwipeRow = { id: string; index: number; content: string; extra?: unknown };
    const all = await chats.listMessages(chatId);
    const swipesByMessage = await chats.getSwipesByMessageId(all.map((row) => row.id));
    const rewrites: Array<{ messageId: string; swipeId: string; mark: ModelRewriteMark }> = [];
    for (const [messageId, swipes] of swipesByMessage) {
      for (const swipe of swipes as SwipeRow[]) {
        const mark = readModelRewriteMark(swipe.extra);
        if (mark && !mark.kept) rewrites.push({ messageId, swipeId: swipe.id, mark });
      }
    }
    const newest = rewrites.reduce<(typeof rewrites)[number] | null>(
      (latest, entry) => (!latest || entry.mark.rewrittenAt > latest.mark.rewrittenAt ? entry : latest),
      null,
    );
    const batchId = parsed.data.batchId ?? newest?.mark.batchId;
    const batch = rewrites.filter((entry) => entry.mark.batchId === batchId);
    if (!batchId || batch.length === 0) return notFound(reply, "There is no rewrite to undo");

    /** The rewrite swipe as it is now, with its current text, if it is still this batch's and still undoable. */
    const currentRewrite = async (messageId: string, swipeId: string) => {
      const swipes = (await chats.getSwipes(messageId)) as SwipeRow[];
      const row = swipes.find((swipe) => swipe.id === swipeId);
      const mark = row ? readModelRewriteMark(row.extra) : null;
      const message = row ? await chats.getMessage(messageId) : null;
      if (!row || !mark || !message || mark.batchId !== batchId || mark.kept) return null;
      const showing = (message.activeSwipeIndex ?? 0) === row.index;
      // The message row holds the text of the swipe it shows; an edit or a continue changes that text first.
      const unchanged =
        !!mark.contentHash && hashRewriteContent(showing ? message.content : row.content) === mark.contentHash;
      return { row, mark, swipes, showing, unchanged };
    };

    let undone = 0;
    const kept = { edited: 0, onlySwipe: 0 };
    for (const entry of batch) {
      let found = await currentRewrite(entry.messageId, entry.swipeId);
      if (!found) continue;
      if (found.unchanged && found.swipes.length > 1 && found.showing) {
        // Show the earlier swipe first, so removing the rewrite never passes through a third swipe.
        const { mark, row, swipes } = found;
        const previous = mark.previousSwipeId
          ? swipes.find((swipe) => swipe.id === mark.previousSwipeId)
          : swipes.find((swipe) => swipe.index === mark.previousSwipeIndex && swipe.id !== row.id);
        if (previous) await chats.setActiveSwipe(entry.messageId, previous.index);
        // Read it again: switching saved the shown text onto the rewrite's row, edits included.
        found = await currentRewrite(entry.messageId, entry.swipeId);
        if (!found) continue;
      }
      if (!found.unchanged || found.swipes.length <= 1) {
        await chats.updateMessageExtraForSwipe(entry.messageId, found.row.index, {
          modelRewrite: { ...found.mark, kept: true },
        });
        if (found.unchanged) kept.onlySwipe += 1;
        else kept.edited += 1;
        continue;
      }
      // By row id: if another swipe has moved into this index meanwhile, nothing is removed.
      if (await chats.removeSwipe(entry.messageId, found.row.index, found.row.id)) undone += 1;
    }
    return { batchId, instruction: batch[0]!.mark.instruction, undone, kept };
  });
}
