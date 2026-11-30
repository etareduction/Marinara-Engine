// ──────────────────────────────────────────────
// Rewrite Roleplay messages with an instruction
// ──────────────────────────────────────────────
// `/rewrite` in the composer drives these routes. Each rewrite is generated with the prompt a normal reply at that
// point of the chat would get (POST /api/generate/dryRun: preset, cards, persona, lorebooks, summary, trackers),
// and saved as a new swipe marked with its batch, so the original stays one swipe back and a whole batch can be
// undone at once. Messages are rewritten one request at a time, oldest first, so each one reads the earlier
// messages as already rewritten.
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
  /** The swipe that was showing before the rewrite, which undo shows again. */
  previousSwipeIndex: number;
  rewrittenAt: string;
}

function readModelRewriteMark(extra: unknown): ModelRewriteMark | null {
  const mark = parseExtra(extra).modelRewrite;
  if (!mark || typeof mark !== "object" || Array.isArray(mark)) return null;
  const { batchId, instruction, previousSwipeIndex, rewrittenAt } = mark as Record<string, unknown>;
  if (typeof batchId !== "string" || typeof rewrittenAt !== "string") return null;
  return {
    batchId,
    instruction: typeof instruction === "string" ? instruction : "",
    previousSwipeIndex: typeof previousSwipeIndex === "number" ? previousSwipeIndex : 0,
    rewrittenAt,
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
      const created = await chats.addSwipe(messageId, rewritten, false);
      const mark: ModelRewriteMark = {
        batchId,
        instruction,
        previousSwipeIndex,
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
   * Removes every swipe of one rewrite batch (the newest unless `batchId` names one) and shows again the swipe each
   * message showed before. A rewrite that is its message's only swipe left stays.
   */
  app.post<{ Params: { chatId: string } }>("/:chatId/rewrite/undo", async (req, reply) => {
    const parsed = undoSchema.safeParse(req.body ?? {});
    if (!parsed.success) return reply.status(400).send({ error: "Invalid batch id" });
    const { chatId } = req.params;
    if (!(await chats.getById(chatId))) return notFound(reply, "Chat not found");

    const all = await chats.listMessages(chatId);
    const swipesByMessage = await chats.getSwipesByMessageId(all.map((row) => row.id));
    const rewrites: Array<{ messageId: string; index: number; mark: ModelRewriteMark }> = [];
    for (const [messageId, swipes] of swipesByMessage) {
      for (const swipe of swipes as Array<{ index: number; extra?: unknown }>) {
        const mark = readModelRewriteMark(swipe.extra);
        if (mark) rewrites.push({ messageId, index: swipe.index, mark });
      }
    }
    const newest = rewrites.reduce<(typeof rewrites)[number] | null>(
      (latest, entry) => (!latest || entry.mark.rewrittenAt > latest.mark.rewrittenAt ? entry : latest),
      null,
    );
    const batchId = parsed.data.batchId ?? newest?.mark.batchId;
    const batch = rewrites.filter((entry) => entry.mark.batchId === batchId);
    if (!batchId || batch.length === 0) return notFound(reply, "There is no rewrite to undo");

    let undone = 0;
    // Highest index first, so removing one swipe never moves another swipe of the batch on the same message.
    batch.sort((a, b) => b.index - a.index);
    for (const entry of batch) {
      const before = await chats.getMessage(entry.messageId);
      if (!before) continue;
      const wasShowing = (before.activeSwipeIndex ?? 0) === entry.index;
      const updated = await chats.removeSwipe(entry.messageId, entry.index);
      if (!updated) continue;
      undone += 1;
      if (!wasShowing) continue;
      const { previousSwipeIndex } = entry.mark;
      const target = previousSwipeIndex > entry.index ? previousSwipeIndex - 1 : previousSwipeIndex;
      if ((updated.activeSwipeIndex ?? 0) !== target) await chats.setActiveSwipe(entry.messageId, target);
    }
    return { batchId, instruction: batch[0]!.mark.instruction, undone };
  });
}
