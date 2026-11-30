// ──────────────────────────────────────────────
// Rewrite Roleplay messages with an instruction
// ──────────────────────────────────────────────
// `/rewrite` in the composer drives these routes. Each rewrite is generated with the prompt a normal reply at that
// point of the chat would get (POST /api/generate/dryRun: preset, cards, persona, lorebooks, summary, trackers),
// and saved as a new swipe marked with its batch, so the original stays one swipe back and a whole batch can be
// undone at once. Messages are rewritten one request at a time, oldest first, so each one reads the earlier
// messages as already rewritten.
import { createHash } from "node:crypto";
import { extractLeadingThinkingBlocks } from "@marinara-engine/shared";
import type { FastifyInstance, FastifyReply } from "fastify";
import { z } from "zod";
import { logDebugOverride, logger } from "../lib/logger.js";
import { resolveChatUserIdentity } from "../services/chat-user-identity.js";
import { resolveGameConnection } from "../services/game/connection.service.js";
import { parseExtra } from "../services/generation/prompt-attachments.js";
import type { ChatMessage } from "../services/llm/base-provider.js";
import { createLLMProvider } from "../services/llm/provider-registry.js";
import { createCharactersStorage } from "../services/storage/characters.storage.js";
import { createChatsStorage } from "../services/storage/chats.storage.js";
import { createConnectionsStorage } from "../services/storage/connections.storage.js";
import { newId } from "../utils/id-generator.js";
import { notFound } from "../utils/not-found.js";
import { readPersonaSnapshotName, resolveCharacterNameMap } from "./generate/generate-route-utils.js";
import { forwardDryRun } from "./generate/prompt-preview.js";

const instructionSchema = z.string().trim().min(1).max(4000);
const rewriteMessageSchema = z.object({
  instruction: instructionSchema,
  /** Groups the swipes of one /rewrite so they can be undone together. A new batch starts without one. */
  batchId: z.string().trim().min(1).max(100).optional(),
  /** The UI debug mode: logs what this route adds to the prompt even when the log level hides debug lines. */
  debugMode: z.boolean().optional(),
});
const planSchema = z.object({ instruction: instructionSchema, debugMode: z.boolean().optional() });
const undoSchema = z.object({ batchId: z.string().trim().min(1).max(100).optional() });

const REWRITABLE_ROLES = new Set(["user", "assistant", "narrator"]);
/** How many recent messages the model may choose from when /rewrite is given no count or range. */
export const REWRITE_PLAN_CANDIDATE_LIMIT = 30;
const PLAN_EXCERPT_CHARS = 160;
const INSTRUCTION_ERROR = "An instruction of 1 to 4000 characters is required";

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

/** The guidance that turns the next reply into a rewrite of `original`. It goes in as a generation guide. */
export function buildRewriteGuide(input: { original: string; instruction: string; speaker: string }): string {
  return [
    `This turn is a rewrite of an existing message by ${input.speaker}, not a new message.`,
    `Rewrite the message inside <message_to_rewrite> so that it follows this instruction: ${input.instruction}`,
    "Keep the same speaker, point of view, tense and formatting. Change what the instruction asks for and whatever has to change with it, keep everything else, stay consistent with the story so far, and do not continue past the end of the message.",
    "Reply with the rewritten message only.",
    `<message_to_rewrite>\n${input.original.replace(/<\/message_to_rewrite>/gi, "</message_to_rewrite >")}\n</message_to_rewrite>`,
  ].join("\n");
}

/** The model's answer without leading reasoning, a code fence, or the rewrite tags wrapped around all of it. */
export function cleanRewrittenMessage(text: string): string {
  let cleaned = extractLeadingThinkingBlocks(text).content.trim();
  const fence = cleaned.match(/^```[a-zA-Z0-9_-]*\r?\n([\s\S]*?)\r?\n?```$/);
  if (fence) cleaned = fence[1]!.trim();
  const block = cleaned.match(/^<message_to_rewrite>\s*([\s\S]*?)\s*<\/message_to_rewrite>$/i);
  if (block) cleaned = block[1]!.trim();
  return cleaned;
}

/** The message numbers in the model's answer to a plan request: a JSON `messages` list, or failing that any list. */
export function parseRewritePlan(text: string): number[] | null {
  const answer = extractLeadingThinkingBlocks(text).content;
  const isNumber = (value: unknown): value is number => Number.isInteger(value) && (value as number) > 0;
  const json = answer.match(/\{[\s\S]*\}/);
  if (json) {
    try {
      const parsed = JSON.parse(json[0]) as { messages?: unknown };
      if (Array.isArray(parsed.messages)) return parsed.messages.filter(isNumber);
    } catch {
      // Fall through to a bare list.
    }
  }
  const list = answer.match(/\[([\d\s,]*)\]/);
  if (!list) return null;
  return list[1]!
    .split(",")
    .map((part) => Number.parseInt(part.trim(), 10))
    .filter(isNumber);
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
  const connections = createConnectionsStorage(app.db);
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
   * POST /api/chats/:chatId/messages/:messageId/rewrite
   * Rewrites one user, assistant or narrator message with the chat's normal reply prompt and adds the result as
   * its active swipe, marked with the batch. Returns the message and the batch id for the run's next message.
   */
  app.post<{ Params: { chatId: string; messageId: string } }>(
    "/:chatId/messages/:messageId/rewrite",
    async (req, reply) => {
      const parsed = rewriteMessageSchema.safeParse(req.body ?? {});
      if (!parsed.success) return reply.status(400).send({ error: INSTRUCTION_ERROR });
      const { instruction, debugMode = false } = parsed.data;
      const batchId = parsed.data.batchId ?? newId();
      const { chatId, messageId } = req.params;

      const chat = await loadRoleplayChat(chatId, reply);
      if (!chat) return reply;
      const message = await chats.getMessage(messageId);
      if (!message || message.chatId !== chatId) return notFound(reply, "Message not found");
      if (!REWRITABLE_ROLES.has(message.role)) {
        return reply.status(400).send({ error: "Only your messages and the AI's replies can be rewritten" });
      }

      const speakerOf = await speakerNames(chat, [message]);
      const guide = buildRewriteGuide({ original: message.content, instruction, speaker: speakerOf(message) });
      logDebugOverride(
        debugMode,
        "[debug/rewrite] guide added to the reply prompt of message %s:\n%s",
        messageId,
        guide,
      );

      // The prompt a reply at this point of the chat would get: the history before the message, with the guide
      // last. A user message is rewritten the way Impersonate writes one.
      const isUser = message.role === "user";
      const response = await forwardDryRun(app, req, {
        chatId,
        regenerateMessageId: messageId,
        generationGuide: guide,
        ...(isUser ? { impersonate: true } : message.characterId ? { forCharacterId: message.characterId } : {}),
        streaming: false,
        injectLorebook: true,
        injectTrackers: true,
        injectChatSummary: true,
      });
      if (response.statusCode !== 200) {
        logger.warn("[rewrite] The reply prompt run failed for message %s (%d)", messageId, response.statusCode);
        return sendDryRunFailure(reply, response, "The rewrite could not be generated");
      }
      const result = response.json<{ content?: unknown; aborted?: unknown }>();
      if (result.aborted === true) return reply.status(502).send({ error: "The rewrite was stopped" });
      const rewritten = cleanRewrittenMessage(typeof result.content === "string" ? result.content : "");
      if (!rewritten) return reply.status(502).send({ error: "The model returned an empty rewrite" });

      const previousSwipeIndex = message.activeSwipeIndex ?? 0;
      const previousSwipe = ((await chats.getSwipes(messageId)) as Array<{ id: string; index: number }>).find(
        (swipe) => swipe.index === previousSwipeIndex,
      );
      const created = await chats.addSwipe(messageId, rewritten, false);
      // addSwipe can reshape a user message's text (typed commands), so the hash is of the text it saved.
      const saved = await chats.getMessage(messageId);
      const mark: ModelRewriteMark = {
        batchId,
        instruction,
        ...(previousSwipe ? { previousSwipeId: previousSwipe.id } : {}),
        previousSwipeIndex,
        contentHash: hashRewriteContent(saved?.content ?? rewritten),
        rewrittenAt: new Date().toISOString(),
      };
      await chats.updateMessageExtraForSwipe(messageId, created.index, { modelRewrite: mark });
      return { message: await chats.getMessage(messageId), batchId };
    },
  );

  /**
   * POST /api/chats/:chatId/rewrite/plan
   * Asks the chat's model which recent messages an instruction needs rewritten. The model reads the chat's normal
   * reply prompt and a numbered list of the candidates, and answers with message numbers.
   */
  app.post<{ Params: { chatId: string } }>("/:chatId/rewrite/plan", async (req, reply) => {
    const parsed = planSchema.safeParse(req.body ?? {});
    if (!parsed.success) return reply.status(400).send({ error: INSTRUCTION_ERROR });
    const { instruction, debugMode = false } = parsed.data;
    const { chatId } = req.params;
    const chat = await loadRoleplayChat(chatId, reply);
    if (!chat) return reply;

    const candidates = (await chats.listMessages(chatId))
      .map((row, index) => ({ row, number: index + 1 }))
      .filter(
        ({ row }) =>
          REWRITABLE_ROLES.has(row.role) && row.content.trim() && parseExtra(row.extra).hiddenFromAI !== true,
      )
      .slice(-REWRITE_PLAN_CANDIDATE_LIMIT);
    if (candidates.length === 0) return { messageIds: [], numbers: [] };

    let resolved: Awaited<ReturnType<typeof resolveGameConnection>>;
    try {
      resolved = await resolveGameConnection(connections, null, chat);
    } catch (error) {
      return reply.status(400).send({ error: error instanceof Error ? error.message : "No model for this chat" });
    }
    const { conn, baseUrl } = resolved;
    if (!conn) return reply.status(400).send({ error: "API connection not found" });

    const preview = await forwardDryRun(app, req, {
      chatId,
      returnPrompt: true,
      streaming: false,
      injectLorebook: true,
      injectTrackers: true,
      injectChatSummary: true,
    });
    if (preview.statusCode !== 200) return sendDryRunFailure(reply, preview, "The chat's prompt could not be prepared");
    const promptMessages = preview.json<{ prompt?: { messages?: ChatMessage[] } }>().prompt?.messages ?? [];

    const speakerOf = await speakerNames(
      chat,
      candidates.map(({ row }) => row),
    );
    const list = candidates
      .map(({ row, number }) => {
        const text = row.content.replace(/\s+/g, " ").trim();
        return `#${number} ${speakerOf(row)}: ${text.length > PLAN_EXCERPT_CHARS ? `${text.slice(0, PLAN_EXCERPT_CHARS)}…` : text}`;
      })
      .join("\n");
    // ponytail: the list goes after a prompt already fitted to the context, inside the room it keeps for the reply
    // (30 short lines, about 1,500 tokens). A chat whose reply room is smaller than that needs the list fitted too.
    const request = [
      "[Pause the story. This is a request from the user, not a turn of the story.]",
      `The user wants to rewrite part of the story so that it follows this instruction: ${instruction}`,
      "These are the most recent messages, numbered as in the chat, with their opening words:",
      list,
      "Pick the messages that have to be rewritten for the story to follow the instruction: the ones the instruction is about, and later ones that would contradict them otherwise. Leave out messages that can stay as they are.",
      'Reply with JSON only, like {"messages": [12, 14]}. Reply {"messages": []} if nothing needs to change.',
    ].join("\n");
    logDebugOverride(
      debugMode,
      "[debug/rewrite] plan request added to the reply prompt of chat %s:\n%s",
      chatId,
      request,
    );

    const provider = createLLMProvider(
      conn.provider,
      baseUrl,
      conn.apiKey,
      conn.maxContext,
      conn.openrouterProvider,
      conn.maxTokensOverride,
      conn.claudeFastMode === "true",
      conn.treatAsLocalEndpoint === "true",
      conn.defaultParameters,
      conn.id,
    );
    let answer: string;
    try {
      const result = await provider.chatComplete([...promptMessages, { role: "user", content: request }], {
        model: conn.model,
        maxTokens: 1024,
      });
      answer = result.content ?? "";
    } catch (error) {
      logger.error(error, "[rewrite] The plan call failed for chat %s", chatId);
      return reply.status(502).send({ error: error instanceof Error ? error.message : "The model call failed" });
    }
    logDebugOverride(debugMode, "[debug/rewrite] plan answer for chat %s: %s", chatId, answer);
    const numbers = parseRewritePlan(answer);
    if (!numbers) return reply.status(502).send({ error: "The model did not say which messages to rewrite" });
    const picked = new Set(numbers);
    const chosen = candidates.filter(({ number }) => picked.has(number));
    return { messageIds: chosen.map(({ row }) => row.id), numbers: chosen.map(({ number }) => number) };
  });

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
