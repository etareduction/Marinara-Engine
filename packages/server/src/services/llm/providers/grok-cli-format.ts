// What Marinara sends the Grok CLI and reads back: the prompt, the request's arguments, the JSON result, the model
// list and the error text. No Node here: grok-subscription.provider.ts runs the CLI and owns its files.
import type { ChatMessage, ChatOptions, LLMUsage } from "../base-provider.js";
import { isXaiConfigurableReasoningModel, supportsXhighReasoningEffort } from "@marinara-engine/shared";

const GROK_ERROR_PREVIEW_CHARS = 2000;
// 32k stays the DEFAULT window: very large roleplay prompts can make the
// local CLI hit its own turn limit, so the conservative floor is kept for
// connections that never touched the setting. It is no longer a hard cap —
// prompts travel via --prompt-file (the inline `-p` argv ceiling is gone),
// so an explicitly configured Max Context Window is honored as-is.
const GROK_CLI_DEFAULT_CONTEXT_TOKENS = 32_000;
export const GROK_CLI_MAX_TURNS = 8;
export const GROK_CLI_SAFE_HEADLESS_MODEL_ID = "grok-composer-2.5-fast";
const GROK_CLI_SYSTEM_PROMPT =
  "You are Marinara Engine's one-shot chat completion backend. Return exactly one assistant response for the transcript. Do not inspect files, run tools, ask clarifying questions, plan, or continue beyond the final answer.";
const STALE_GROK_CLI_MODEL_IDS = new Set(["grok-build-latest", "grok-build-0.1"]);
/**
 * The agent definition Marinara runs the CLI as (`--agent`). The CLI's default agent sends its own coding-agent prompt,
 * a list of every skill it finds (in the home folder, its bundled set and plugins: about 4.5k tokens on one machine),
 * and a message of workspace details and the account's coding rules before the transcript. A chat request has no tools
 * and can use none of them. `promptMode: full` makes the body below the whole system prompt, on every model:
 * `--system-prompt-override` only replaced the prompt on the CLI's default model. The rest turns off skill discovery,
 * AGENTS.md files and that message.
 */
export const GROK_CLI_AGENT_DEFINITION = `---
name: marinara-one-shot
description: Marinara Engine's one-shot chat completion backend.
promptMode: full
discoverSkills: false
agents_md: false
userMessageTemplate: ""
---

${GROK_CLI_SYSTEM_PROMPT}
`;

type GrokCliJsonUsage = {
  input_tokens?: unknown;
  cache_read_input_tokens?: unknown;
  cache_creation_input_tokens?: unknown;
  output_tokens?: unknown;
  reasoning_tokens?: unknown;
  total_tokens?: unknown;
};

/**
 * The CLI reports uncached input, cache reads and cache writes as separate buckets; the prompt count here includes all
 * three, as on OpenAI-compatible routes.
 */
function grokCliResult(
  text: string,
  usage: GrokCliJsonUsage | undefined,
  stopReason: unknown,
): { text: string; usage?: LLMUsage } {
  if (!usage || typeof usage !== "object") return { text };
  const count = (value: unknown) => (typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : 0);
  const cachedPromptTokens = count(usage.cache_read_input_tokens);
  const cacheWritePromptTokens = count(usage.cache_creation_input_tokens);
  const promptTokens = count(usage.input_tokens) + cachedPromptTokens + cacheWritePromptTokens;
  const completionTokens = count(usage.output_tokens);
  return {
    text,
    usage: {
      promptTokens,
      completionTokens,
      totalTokens: count(usage.total_tokens) || promptTokens + completionTokens,
      cachedPromptTokens,
      cacheWritePromptTokens,
      ...(count(usage.reasoning_tokens) ? { completionReasoningTokens: count(usage.reasoning_tokens) } : {}),
      finishReason: stopReason === "max_tokens" ? "length" : "stop",
    },
  };
}

/**
 * The text and usage of the CLI's headless JSON result (`--output-format json`). Returns null for output that is not
 * that envelope.
 */
export function parseGrokCliJsonResult(stdout: string): { text: string; usage?: LLMUsage } | null {
  const trimmed = stripAnsi(stdout).trim();
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed.slice(trimmed.indexOf("{")));
  } catch {
    return null;
  }
  // Only the CLI's own envelope (it carries sessionId and stopReason): a plain reply that merely contains a JSON
  // object with a text field is returned whole by the caller.
  const envelope = parsed as { text?: unknown; sessionId?: unknown; stopReason?: unknown } | null;
  if (
    !envelope ||
    typeof envelope !== "object" ||
    typeof envelope.text !== "string" ||
    (typeof envelope.sessionId !== "string" && typeof envelope.stopReason !== "string")
  )
    return null;
  const { text, usage, stopReason } = parsed as { text: string; usage?: GrokCliJsonUsage; stopReason?: unknown };
  return grokCliResult(text, usage, stopReason);
}

type GrokCliEvent = { type: string; data?: unknown; message?: unknown; usage?: GrokCliJsonUsage; stopReason?: unknown };

/** The lines of `--output-format streaming-json` output that are events: JSON objects with a `type`. */
function readGrokCliEvents(stdout: string): GrokCliEvent[] {
  return stripAnsi(stdout)
    .split(/\r?\n/)
    .flatMap((line) => {
      if (!line.trimStart().startsWith("{")) return [];
      try {
        const event: unknown = JSON.parse(line);
        return event && typeof event === "object" && typeof (event as { type?: unknown }).type === "string"
          ? [event as GrokCliEvent]
          : [];
      } catch {
        return [];
      }
    });
}

/**
 * The text and usage of the CLI's streamed result (`--output-format streaming-json`), one JSON event per line:
 * `thought` and `text` deltas while the model works, then an `end` event with the stop reason and the turn's usage.
 * Returns null for output with no events.
 */
export function parseGrokCliStreamingResult(stdout: string): { text: string; usage?: LLMUsage } | null {
  const events = readGrokCliEvents(stdout);
  if (!events.length) return null;
  const text = events
    .map((event) => (event.type === "text" && typeof event.data === "string" ? event.data : ""))
    .join("");
  const end = events.filter((event) => event.type === "end").at(-1);
  return grokCliResult(text, end?.usage, end?.stopReason);
}

/** What to quote from the CLI's output in an error: its error events, or all of it when it printed no events. */
export function grokCliErrorOutput(stdout: string): string {
  const events = readGrokCliEvents(stdout);
  if (!events.length) return stdout;
  return events
    .flatMap((event) => (event.type === "error" && typeof event.message === "string" ? [event.message] : []))
    .join("\n");
}

export interface GrokCliModel {
  id: string;
  name: string;
  context?: number;
}

export function stripAnsi(value: string): string {
  return value.replace(/\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])/g, "");
}

export function normalizeGrokCliModelForFlag(model: string): string {
  const trimmed = model.trim();
  return STALE_GROK_CLI_MODEL_IDS.has(trimmed) ? "" : trimmed;
}

/**
 * The CLI's `--reasoning-effort` for a request, or null to send none. Only Grok models whose effort the CLI sets take
 * one (`grok models` lists low, medium and high, and extra high from Grok 4.6). Off and an unset level send nothing,
 * so the CLI keeps the model's own default, high for each of them: a Grok model cannot turn reasoning off.
 */
export function grokCliReasoningEffort(
  model: string,
  effort: ChatOptions["reasoningEffort"],
): "low" | "medium" | "high" | "xhigh" | null {
  if (!effort || effort === "none" || !isXaiConfigurableReasoningModel(model)) return null;
  if (effort === "xhigh" || effort === "max") return supportsXhighReasoningEffort(model) ? "xhigh" : "high";
  // The CLI's lowest level is low.
  if (effort === "minimal") return "low";
  return effort;
}

export function normalizeGrokCliContextWindow(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return GROK_CLI_DEFAULT_CONTEXT_TOKENS;
  // No upper clamp on explicit values: --prompt-file delivery removed the
  // transport-size reason for one, so a deliberately configured max context
  // flows through as-is. Oversized values fail soft via the existing
  // "max turns reached" guidance rather than being silently capped.
  return Math.floor(value);
}

function titleCaseModelId(id: string): string {
  return id
    .split(/[-_:/.]+/)
    .filter(Boolean)
    .map((part) => (/^\d+$/.test(part) ? part : part.charAt(0).toUpperCase() + part.slice(1)))
    .join(" ");
}

function normalizeModelToken(value: string): string | null {
  const token = value
    .trim()
    .replace(/^["'`([{<]+/, "")
    .replace(/[)"'`,\]}>:;]+$/, "");
  return /^grok[a-z0-9._:/-]*$/i.test(token) ? token : null;
}

function isLikelyUnavailableModelLine(line: string): boolean {
  return /\b(no\s+access|access\s+denied|unauthori[sz]ed|forbidden|not\s+available\s+(?:to|for)\s+(?:this\s+)?(?:account|login|user|subscription|plan)|unavailable\s+(?:to|for)\s+(?:this\s+)?(?:account|login|user|subscription|plan)|not\s+enabled\s+(?:for|on)\s+(?:this\s+)?(?:account|login|user|subscription|plan))\b/i.test(
    line,
  );
}

export function parseGrokCliModelsOutput(output: string): GrokCliModel[] {
  const models: GrokCliModel[] = [];
  const seen = new Set<string>();
  const addModel = (id: string, label?: string) => {
    if (seen.has(id)) return;
    seen.add(id);
    const name = label?.trim() && !/^grok[a-z0-9._:/-]*$/i.test(label.trim()) ? label.trim() : titleCaseModelId(id);
    models.push({ id, name, context: GROK_CLI_DEFAULT_CONTEXT_TOKENS });
  };

  for (const rawLine of stripAnsi(output).split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || /^[-|+\s]+$/.test(line) || /^(available\s+)?models?$/i.test(line)) continue;
    if (isLikelyUnavailableModelLine(line)) continue;

    if (line.includes("|")) {
      const cells = line
        .split("|")
        .map((cell) => cell.trim())
        .filter(Boolean);
      const modelCellIndex = cells.findIndex((cell) => normalizeModelToken(cell));
      if (modelCellIndex >= 0) {
        const modelCell = cells[modelCellIndex];
        const id = modelCell ? normalizeModelToken(modelCell) : null;
        if (id) addModel(id, cells.filter((_, index) => index !== modelCellIndex).join(" "));
      }
      continue;
    }

    const tokens = line.split(/\s+/);
    const tokenIndex = tokens.findIndex((token) => normalizeModelToken(token));
    if (tokenIndex < 0) continue;

    const token = tokens[tokenIndex];
    if (!token) continue;
    const id = normalizeModelToken(token);
    if (!id) continue;
    const label = line
      .slice(line.indexOf(token) + token.length)
      .replace(/^\s*[-–—:]\s*/, "")
      .replace(/\s*\(.*?\)\s*/g, " ")
      .trim();
    addModel(id, label);
  }

  return models;
}

export function preferHeadlessGrokCliModels(models: GrokCliModel[]): GrokCliModel[] {
  const safeHeadlessModel = models.find((model) => model.id === GROK_CLI_SAFE_HEADLESS_MODEL_ID);
  if (safeHeadlessModel) return [safeHeadlessModel];

  return [...models].sort((a, b) => {
    const aComposer = a.id.toLowerCase().startsWith("grok-composer-") ? 0 : 1;
    const bComposer = b.id.toLowerCase().startsWith("grok-composer-") ? 0 : 1;
    return aComposer - bComposer || a.name.localeCompare(b.name) || a.id.localeCompare(b.id);
  });
}

function roleLabel(role: ChatMessage["role"]): string {
  switch (role) {
    case "system":
      return "System";
    case "assistant":
      return "Assistant";
    case "tool":
      return "Tool";
    default:
      return "User";
  }
}

function attachmentNotice(message: ChatMessage): string {
  const notices: string[] = [];
  if (message.images?.length)
    notices.push(`[${message.images.length} image attachment(s) omitted: Grok CLI provider is text-only.]`);
  if (message.files?.length)
    notices.push(`[${message.files.length} file attachment(s) omitted: Grok CLI provider is text-only.]`);
  if (message.media?.length)
    notices.push(`[${message.media.length} media attachment(s) omitted: Grok CLI provider is text-only.]`);
  return notices.length ? `\n${notices.join("\n")}` : "";
}

export function buildGrokPrompt(messages: ChatMessage[]): string {
  const transcript = messages
    .map((message) => {
      const content = message.content?.trim() || "(empty)";
      return `<${roleLabel(message.role)}>\n${content}${attachmentNotice(message)}\n</${roleLabel(message.role)}>`;
    })
    .join("\n\n");

  return [
    "You are responding as the assistant for Marinara Engine.",
    "Follow the system/developer/user instructions in the transcript exactly.",
    "Return only the assistant response for the latest user turn. Do not describe these wrapper tags.",
    "",
    transcript,
  ].join("\n");
}

export function compactGrokError(stderr: string, stdout: string, fallback: string): string {
  const combined = stripAnsi([stderr, stdout].filter((part) => part.trim()).join("\n")).trim();
  return (combined || fallback).replace(/\s+/g, " ").slice(0, GROK_ERROR_PREVIEW_CHARS);
}

export function grokInstallHint(): string {
  return "Confirm `grok` is installed and `grok login` was run by the same OS user/HOME as the Marinara server.";
}

/**
 * The arguments of a one-shot chat request: the prompt in `promptFile`, no tools, `cwd` as its folder, run as the agent
 * in `agentFile` (see `GROK_CLI_AGENT_DEFINITION`), with `effort` when one is set.
 */
export function grokCliChatArgs(args: {
  promptFile: string;
  cwd: string;
  cliModel: string;
  agentFile: string;
  effort?: string | null;
}): string[] {
  const cliArgs = [
    "--no-auto-update",
    "--prompt-file",
    args.promptFile,
    // Streamed JSON reports real token use, cache reads included; plain output had only estimates. It also prints a
    // reasoning summary every few seconds while the model thinks, and each chunk of output renews the inactivity
    // timeout. The one-shot `json` format printed nothing until the answer was done, so a long reasoning pass looked
    // like a hung provider.
    "--output-format",
    "streaming-json",
    "--agent",
    args.agentFile,
    "--verbatim",
    "--no-plan",
    "--no-subagents",
    "--no-memory",
    "--disable-web-search",
    // No tools: allowing one and removing it leaves none, and the two always-on MCP tools go too. Their definitions
    // were ~8k tokens of every request; with the home setup off as well, a 5.6k-token prompt went from 25.9k input
    // tokens to 12.2k.
    "--tools",
    "read_file",
    "--disallowed-tools",
    "read_file,run_terminal_command,search_tool,use_tool",
    "--max-turns",
    String(GROK_CLI_MAX_TURNS),
    // Sessions stay on this machine. In writeback mode the CLI syncs session history to code.grok.com, and xAI's
    // remote settings choose the default. The flag is hidden from `grok --help`.
    "--storage-mode",
    "local",
    "--cwd",
    args.cwd,
  ];
  if (args.cliModel) cliArgs.push("-m", args.cliModel);
  if (args.effort) cliArgs.push("--reasoning-effort", args.effort);
  return cliArgs;
}
