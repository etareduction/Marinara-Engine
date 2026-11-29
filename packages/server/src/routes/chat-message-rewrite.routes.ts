// ──────────────────────────────────────────────
// Rewrite a chat message with an instruction
// ──────────────────────────────────────────────
// `/rewrite` in the composer calls this once per message, oldest first. Each call reads the chat as it is
// then, so a message sees the earlier messages already rewritten. The rewrite is added as a new swipe, so the
// original stays one swipe away.
import type { FastifyInstance } from "fastify";
import { z } from "zod";
import { logDebugOverride, logger } from "../lib/logger.js";
import { resolveChatUserIdentity } from "../services/chat-user-identity.js";
import { resolveGameConnection } from "../services/game/connection.service.js";
import { parseExtra } from "../services/generation/prompt-attachments.js";
import { createLLMProvider } from "../services/llm/provider-registry.js";
import { createCharactersStorage } from "../services/storage/characters.storage.js";
import { createChatsStorage } from "../services/storage/chats.storage.js";
import { createConnectionsStorage } from "../services/storage/connections.storage.js";
import { notFound } from "../utils/not-found.js";
import { readPersonaSnapshotName, resolveCharacterNameMap } from "./generate/generate-route-utils.js";

const rewriteMessageSchema = z.object({
  instruction: z.string().trim().min(1).max(4000),
  /** The UI debug mode: logs the prompt sent to the model even when the log level hides debug lines. */
  debugMode: z.boolean().optional(),
});

const REWRITABLE_ROLES = new Set(["user", "assistant", "narrator"]);
/** Earlier messages sent as context, newest first until one of these limits is reached. */
const HISTORY_MESSAGE_LIMIT = 30;
const HISTORY_CHAR_LIMIT = 60_000;
const HISTORY_CHAR_FLOOR = 8_000;

export const MESSAGE_REWRITE_SYSTEM_PROMPT = [
  "You rewrite one message of an ongoing story or chat, following the user's instruction.",
  "Rules:",
  "- Return ONLY the rewritten text of that one message: no speaker name, no <message> tags, no notes, no code fences.",
  "- Keep the same speaker, point of view, tense and formatting style (paragraphs, quotation marks, asterisks, markdown) unless the instruction says otherwise.",
  "- Change what the instruction asks for and whatever has to change with it. Keep everything else.",
  "- Stay consistent with the earlier messages; some of them may already have been rewritten with the same instruction.",
  "- Do not continue the story past the end of this message, and do not write other speakers' turns unless the original message did.",
  "- Keep roughly the original length unless the instruction asks for longer or shorter.",
].join("\n");

export interface RewriteTranscriptMessage {
  speaker: string;
  content: string;
}

function messageBlock({ speaker, content }: RewriteTranscriptMessage): string {
  const name = speaker.replace(/["\r\n<>]+/g, " ").trim() || "Unknown";
  // A message that contains the closing tag must not end its block early.
  return `<message speaker="${name}">\n${content.replace(/<\/message>/gi, "</message >")}\n</message>`;
}

/** The prompt for one message: its earlier context, the message itself and the instruction. */
export function buildMessageRewritePrompt(input: {
  history: RewriteTranscriptMessage[];
  target: RewriteTranscriptMessage;
  instruction: string;
}): Array<{ role: "system" | "user"; content: string }> {
  const history = input.history.length
    ? `Earlier messages, oldest first (context only, do not output them):\n${input.history.map(messageBlock).join("\n")}\n\n`
    : "";
  return [
    { role: "system", content: MESSAGE_REWRITE_SYSTEM_PROMPT },
    {
      role: "user",
      content:
        `${history}The message to rewrite:\n${messageBlock(input.target)}\n\n` +
        `Instruction: ${input.instruction}\n\nReply with the rewritten message only.`,
    },
  ];
}

/** The model's answer without a code fence or a <message> block wrapped around all of it. */
export function cleanRewrittenMessage(text: string): string {
  let cleaned = text.trim();
  const fence = cleaned.match(/^```[a-zA-Z0-9_-]*\r?\n([\s\S]*?)\r?\n?```$/);
  if (fence) cleaned = fence[1]!.trim();
  const block = cleaned.match(/^<message(?:\s[^>]*)?>\s*([\s\S]*?)\s*<\/message>$/i);
  if (block) cleaned = block[1]!.trim();
  return cleaned;
}

/**
 * The newest earlier messages that fit, oldest first. Hidden-from-AI and system messages are left out, as the
 * chat's own prompt leaves them out.
 * ponytail: counts characters, not tokens, against half the model's context (about 4 characters a token). The
 * chat's prompt preset, cards and lorebooks are not sent; the original message carries the voice. If rewrites
 * drift from the characters, build this from the chat's prompt assembly instead.
 */
function selectHistory(
  earlier: Array<{ role: string; content: string; extra: unknown; speaker: string }>,
  maxContext: number | null | undefined,
): RewriteTranscriptMessage[] {
  const charBudget = Math.min(
    HISTORY_CHAR_LIMIT,
    Math.max(
      HISTORY_CHAR_FLOOR,
      typeof maxContext === "number" && maxContext > 0 ? maxContext * 2 : HISTORY_CHAR_LIMIT,
    ),
  );
  const picked: RewriteTranscriptMessage[] = [];
  let used = 0;
  for (let index = earlier.length - 1; index >= 0 && picked.length < HISTORY_MESSAGE_LIMIT; index -= 1) {
    const message = earlier[index]!;
    if (!REWRITABLE_ROLES.has(message.role) || parseExtra(message.extra).hiddenFromAI === true) continue;
    const content = message.content.trim();
    if (!content) continue;
    if (used + content.length > charBudget) break;
    used += content.length;
    picked.unshift({ speaker: message.speaker, content });
  }
  return picked;
}

function parseCharacterIds(value: unknown): string[] {
  try {
    const parsed: unknown = typeof value === "string" ? JSON.parse(value) : value;
    return Array.isArray(parsed) ? parsed.filter((id): id is string => typeof id === "string") : [];
  } catch {
    return [];
  }
}

export async function chatMessageRewriteRoutes(app: FastifyInstance) {
  const chats = createChatsStorage(app.db);
  const characters = createCharactersStorage(app.db);
  const connections = createConnectionsStorage(app.db);

  /**
   * POST /api/chats/:chatId/messages/:messageId/rewrite
   * Rewrites one user, assistant or narrator message with the chat's model and adds the result as its active
   * swipe. Non-streaming; the client shows progress per message.
   */
  app.post<{ Params: { chatId: string; messageId: string } }>(
    "/:chatId/messages/:messageId/rewrite",
    async (req, reply) => {
      const parsed = rewriteMessageSchema.safeParse(req.body ?? {});
      if (!parsed.success) {
        return reply.status(400).send({ error: "An instruction of 1 to 4000 characters is required" });
      }
      const { instruction, debugMode = false } = parsed.data;
      const { chatId, messageId } = req.params;

      const chat = await chats.getById(chatId);
      if (!chat) return notFound(reply, "Chat not found");
      if (chat.mode === "game") {
        return reply.status(400).send({ error: "Game Mode turns can't be rewritten" });
      }
      const message = await chats.getMessage(messageId);
      if (!message || message.chatId !== chatId) return notFound(reply, "Message not found");
      if (!REWRITABLE_ROLES.has(message.role)) {
        return reply.status(400).send({ error: "Only your messages and the AI's replies can be rewritten" });
      }

      let resolved: Awaited<ReturnType<typeof resolveGameConnection>>;
      try {
        resolved = await resolveGameConnection(connections, null, chat);
      } catch (error) {
        return reply.status(400).send({ error: error instanceof Error ? error.message : "No model for this chat" });
      }
      const { conn, baseUrl } = resolved;
      if (!conn) return reply.status(400).send({ error: "API connection not found" });

      const all = await chats.listMessages(chatId);
      const targetIndex = all.findIndex((row) => row.id === messageId);
      const earlier = all.slice(0, Math.max(0, targetIndex));
      const characterIds = [
        ...new Set([
          ...parseCharacterIds(chat.characterIds),
          ...[...earlier, message].flatMap((row) => (row.characterId ? [row.characterId] : [])),
        ]),
      ];
      const [characterNames, persona] = await Promise.all([
        resolveCharacterNameMap(characterIds, (id) => characters.getById(id)),
        resolveChatUserIdentity(characters, chat),
      ]);
      const speakerOf = (row: { role: string; characterId?: string | null; extra?: unknown }) =>
        row.role === "user"
          ? (readPersonaSnapshotName(row.extra) ?? persona?.name ?? "User")
          : ((row.characterId ? characterNames.get(row.characterId) : undefined) ?? "Narrator");

      const prompt = buildMessageRewritePrompt({
        history: selectHistory(
          earlier.map((row) => ({ role: row.role, content: row.content, extra: row.extra, speaker: speakerOf(row) })),
          conn.maxContext,
        ),
        target: { speaker: speakerOf(message), content: message.content },
        instruction,
      });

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
      logDebugOverride(
        debugMode,
        "[debug/rewrite] prompt for message %s (%s):\n%s",
        messageId,
        conn.model,
        prompt.map((part) => `[${part.role}]\n${part.content}`).join("\n\n"),
      );
      let result: Awaited<ReturnType<typeof provider.chatComplete>>;
      try {
        result = await provider.chatComplete(prompt, { model: conn.model });
      } catch (error) {
        logger.error(error, "[rewrite] The model call failed for message %s", messageId);
        return reply.status(502).send({ error: error instanceof Error ? error.message : "The model call failed" });
      }
      if (result.finishReason === "error" || result.finishReason === "abort") {
        return reply.status(502).send({ error: "The model stopped before finishing the rewrite" });
      }
      const rewritten = cleanRewrittenMessage(result.content ?? "");
      if (!rewritten) {
        return reply.status(502).send({ error: "The model returned an empty rewrite" });
      }

      await chats.addSwipe(messageId, rewritten, false);
      return chats.getMessage(messageId);
    },
  );
}
