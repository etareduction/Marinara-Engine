// ──────────────────────────────────────────────
// LLM Provider — Grok CLI (Subscription via local Grok Build auth)
// ──────────────────────────────────────────────
//
// Routes chat requests through the locally-installed `grok` CLI so users can
// use their SuperGrok / X Premium+ CLI subscription without an xAI API key.
// This provider deliberately runs Grok in one-shot, no-tool mode: Marinara owns
// the prompt pipeline, command parsing, and tool execution.
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import {
  BaseLLMProvider,
  markLlmRequestActivity,
  type ChatMessage,
  type ChatOptions,
  type LLMUsage,
} from "../base-provider.js";
import { isDebugAgentsEnabled } from "../../../config/runtime-config.js";
import { logger, logDebugOverride } from "../../../lib/logger.js";
import { DATA_DIR } from "../../../utils/data-dir.js";
import {
  estimateTextTokens,
  isXaiConfigurableReasoningModel,
  supportsXhighReasoningEffort,
} from "@marinara-engine/shared";

// The scratch cwd must live OUTSIDE any git checkout: the grok CLI walks up
// from its working directory to the nearest repo root and indexes the whole
// working tree on every one-shot call (45k+ file opens and ~10s of startup
// CPU on a full Marinara checkout — paid by every chat AND agent request
// when this lived under DATA_DIR). The OS temp dir is never inside a repo;
// a unique directory per run prevents another local user from pre-creating
// the cwd or replacing a predictable path with a symlink.
const GROK_SCRATCH_PREFIX = join(tmpdir(), "marinara-grok-cli-");
const GROK_PROMPT_DIR = join(DATA_DIR, "grok-cli-prompts");
const GROK_ERROR_PREVIEW_CHARS = 2000;
const GROK_MODELS_TIMEOUT_MS = 30 * 1000;
const GROK_REQUEST_TIMEOUT_MS = 10 * 60 * 1000;
// 32k stays the DEFAULT window: very large roleplay prompts can make the
// local CLI hit its own turn limit, so the conservative floor is kept for
// connections that never touched the setting. It is no longer a hard cap —
// prompts travel via --prompt-file (the inline `-p` argv ceiling is gone),
// so an explicitly configured Max Context Window is honored as-is.
const GROK_CLI_DEFAULT_CONTEXT_TOKENS = 32_000;
const GROK_CLI_MAX_TURNS = 8;
const GROK_CLI_SAFE_HEADLESS_MODEL_ID = "grok-composer-2.5-fast";
const GROK_CLI_SYSTEM_PROMPT =
  "You are Marinara Engine's one-shot chat completion backend. Return exactly one assistant response for the transcript. Do not inspect files, run tools, ask clarifying questions, plan, or continue beyond the final answer.";
const STALE_GROK_CLI_MODEL_IDS = new Set(["grok-build-latest", "grok-build-0.1"]);
/**
 * The CLI also loads a coding agent's setup from the home folder: Claude Code and Cursor rules, CLAUDE.md files,
 * skills, hooks and MCP servers. None of it belongs in a chat request, and the rules went to xAI with every prompt
 * (about 5k tokens on one machine). These switch each source off for Marinara's calls only, and `GROK_WORKFLOWS` drops
 * the list of the CLI's workflows from the request.
 */
const GROK_CLI_ENV: Record<string, string> = {
  ...Object.fromEntries(
    ["CLAUDE", "CURSOR"].flatMap((vendor) =>
      ["SKILLS", "RULES", "AGENTS", "MCPS", "HOOKS"].map((surface) => [`GROK_${vendor}_${surface}_ENABLED`, "false"]),
    ),
  ),
  GROK_WORKFLOWS: "0",
  // The CLI's session search index keeps its own copy of each transcript's text, apart from the session folder.
  GROK_SESSION_SEARCH: "0",
};
/**
 * The agent definition Marinara runs the CLI as (`--agent`). The CLI's default agent sends its own coding-agent prompt,
 * a list of every skill it finds (in the home folder, its bundled set and plugins: about 4.5k tokens on one machine),
 * and a message of workspace details and the account's coding rules before the transcript. A chat request has no tools
 * and can use none of them. `promptMode: full` makes the body below the whole system prompt, on every model:
 * `--system-prompt-override` only replaced the prompt on the CLI's default model. The rest turns off skill discovery,
 * AGENTS.md files and that message.
 */
const GROK_CLI_AGENT_DEFINITION = `---
name: marinara-one-shot
description: Marinara Engine's one-shot chat completion backend.
promptMode: full
discoverSkills: false
agents_md: false
userMessageTemplate: ""
---

${GROK_CLI_SYSTEM_PROMPT}
`;
let grokAgentFilePromise: Promise<string> | null = null;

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
function grokCliResult(text: string, usage: GrokCliJsonUsage | undefined, stopReason: unknown) {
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
    } satisfies LLMUsage,
  };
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
function grokCliErrorOutput(stdout: string): string {
  const events = readGrokCliEvents(stdout);
  if (!events.length) return stdout;
  return events
    .flatMap((event) => (event.type === "error" && typeof event.message === "string" ? [event.message] : []))
    .join("\n");
}

/**
 * Runs one CLI command in a scratch cwd of its own, then removes the cwd and what the CLI stored for it. The CLI keeps
 * every run as a session under `$GROK_HOME/sessions/<URL-encoded cwd>/`: the transcript, the system prompt, and a
 * `prompt_history.jsonl` with the full prompt. One machine had 1,561 of Marinara's requests there, 408 MB of chat
 * transcripts. With a cwd per run, that folder holds this run alone. Only folders named after this run's own cwd are
 * removed, so the user's own sessions and parallel requests are left alone.
 */
async function withGrokRunDir<T>(run: (cwd: string) => Promise<T>): Promise<T> {
  const cwd = await mkdtemp(GROK_SCRATCH_PREFIX);
  try {
    return await run(cwd);
  } finally {
    await removeGrokRunData(cwd).catch((err: unknown) => {
      logger.warn({ err }, "[grok-subscription] could not remove the Grok CLI session stored for %s", cwd);
    });
  }
}

async function removeGrokRunData(cwd: string): Promise<void> {
  // The CLI may name the folder after the resolved path (the macOS temp dir is a symlink).
  const cwds = new Set([cwd, await realpath(cwd).catch(() => cwd)]);
  const sessionsDir = join(process.env.GROK_HOME?.trim() || join(homedir(), ".grok"), "sessions");
  const groups = await readdir(sessionsDir).catch(() => [] as string[]);
  await Promise.all(
    groups
      .filter((name) => {
        try {
          return cwds.has(decodeURIComponent(name));
        } catch {
          return false;
        }
      })
      .map((name) => rm(join(sessionsDir, name), { recursive: true, force: true })),
  );
  await rm(cwd, { recursive: true, force: true });
}

/** Written once per process: parallel requests share the file, so it is never rewritten while a CLI may read it. */
function getGrokAgentFile(): Promise<string> {
  grokAgentFilePromise ??= (async () => {
    const file = join(GROK_PROMPT_DIR, "one-shot-agent.md");
    await mkdir(GROK_PROMPT_DIR, { recursive: true, mode: 0o700 });
    await writeFile(file, GROK_CLI_AGENT_DEFINITION, { encoding: "utf8", mode: 0o600 });
    return file;
  })().catch((err: unknown) => {
    grokAgentFilePromise = null;
    throw err;
  });
  return grokAgentFilePromise;
}

export interface GrokCliModel {
  id: string;
  name: string;
  context?: number;
}

interface GrokCliCommandResult {
  code: number | null;
  signal: NodeJS.Signals | null;
  stdout: string;
  stderr: string;
}

class GrokCliCommandError extends Error {
  constructor(
    message: string,
    readonly stdout: string,
    readonly stderr: string,
    readonly code: number | null,
  ) {
    super(message);
  }
}

function stripAnsi(value: string): string {
  return value.replace(/\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])/g, "");
}

function normalizeGrokCliModelForFlag(model: string): string {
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
  return effort;
}

function normalizeGrokCliContextWindow(value: unknown): number {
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

function parseGrokCliModelsOutput(output: string): GrokCliModel[] {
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

function preferHeadlessGrokCliModels(models: GrokCliModel[]): GrokCliModel[] {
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

function buildGrokPrompt(messages: ChatMessage[]): string {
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

function compactGrokError(stderr: string, stdout: string, fallback: string): string {
  const combined = stripAnsi([stderr, stdout].filter((part) => part.trim()).join("\n")).trim();
  return (combined || fallback).replace(/\s+/g, " ").slice(0, GROK_ERROR_PREVIEW_CHARS);
}

function grokInstallHint(): string {
  return "Confirm `grok` is installed and `grok login` was run by the same OS user/HOME as the Marinara server.";
}

async function runGrokCliCommand(
  args: string[],
  options: { cwd: string; timeoutMs: number; signal?: AbortSignal; timeoutLabel: string; inactivityTimeout?: boolean },
): Promise<GrokCliCommandResult> {
  const child = spawn("grok", args, {
    cwd: options.cwd,
    env: { ...process.env, ...GROK_CLI_ENV },
    stdio: ["ignore", "pipe", "pipe"],
  });

  let stdout = "";
  let stderr = "";
  let aborted = false;
  let timedOut = false;
  let requestTimer: NodeJS.Timeout | null = null;
  let killTimer: NodeJS.Timeout | null = null;
  const receiveData = () => {
    markLlmRequestActivity();
    if (options.inactivityTimeout && !aborted && !timedOut) requestTimer?.refresh();
  };

  child.stdout?.on("data", (chunk: Buffer) => {
    if (chunk.length) receiveData();
    stdout += chunk.toString("utf8");
  });
  child.stderr?.on("data", (chunk: Buffer) => {
    if (chunk.length) receiveData();
    stderr += chunk.toString("utf8");
  });

  const terminateChild = () => {
    child.kill("SIGTERM");
    if (killTimer) return;
    killTimer = setTimeout(() => child.kill("SIGKILL"), 2_000);
    killTimer.unref?.();
  };
  const onAbort = () => {
    aborted = true;
    terminateChild();
  };

  requestTimer = setTimeout(() => {
    timedOut = true;
    terminateChild();
  }, options.timeoutMs);
  requestTimer.unref?.();

  if (options.signal) {
    if (options.signal.aborted) onAbort();
    else options.signal.addEventListener("abort", onAbort, { once: true });
  }

  try {
    const result = await new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve, reject) => {
      child.once("error", reject);
      child.once("close", (code, signal) => resolve({ code, signal }));
    });

    if (timedOut) {
      throw new GrokCliCommandError(
        `Grok CLI ${options.timeoutLabel} timed out after ${Math.round(options.timeoutMs / 1000)}s${options.inactivityTimeout ? " without output" : ""}.`,
        stdout,
        stderr,
        result.code,
      );
    }
    if (aborted || options.signal?.aborted) {
      throw new GrokCliCommandError(`Grok CLI ${options.timeoutLabel} was aborted.`, stdout, stderr, result.code);
    }
    return { ...result, stdout, stderr };
  } catch (err) {
    if (err instanceof Error && /ENOENT/.test(err.message)) {
      throw new Error(
        "Grok CLI is not installed or not on PATH. Install it with `curl -fsSL https://x.ai/cli/install.sh | bash`, then run `grok login` as the same OS user that starts Marinara.",
      );
    }
    throw err;
  } finally {
    if (requestTimer) clearTimeout(requestTimer);
    if (killTimer) clearTimeout(killTimer);
    if (options.signal) options.signal.removeEventListener("abort", onAbort);
  }
}

export async function fetchGrokCliModels(): Promise<GrokCliModel[]> {
  const result = await withGrokRunDir((cwd) =>
    runGrokCliCommand(["models"], { cwd, timeoutMs: GROK_MODELS_TIMEOUT_MS, timeoutLabel: "models lookup" }),
  );
  if (result.code !== 0) {
    const detail = compactGrokError(
      result.stderr,
      result.stdout,
      `grok models exited with code ${result.code ?? "unknown"}`,
    );
    throw new Error(`Failed to fetch Grok CLI models: ${detail}. ${grokInstallHint()}`);
  }

  const models = parseGrokCliModelsOutput([result.stdout, result.stderr].filter((part) => part.trim()).join("\n"));
  if (!models.length) {
    throw new Error("Grok CLI did not return any model IDs. Run `grok models` in a terminal to inspect the output.");
  }
  return preferHeadlessGrokCliModels(models);
}

export class GrokSubscriptionProvider extends BaseLLMProvider {
  async *chat(messages: ChatMessage[], options: ChatOptions): AsyncGenerator<string, LLMUsage | void, unknown> {
    const configuredMaxTokens = this.applyMaxTokensCap(options.maxTokens ?? 4096);
    const maxContext = normalizeGrokCliContextWindow(options.maxContext ?? this.maxContextValue ?? undefined);
    const contextFit = this.fitMessagesToContext(messages, {
      ...options,
      maxContext,
      maxTokens: configuredMaxTokens,
      tools: undefined,
      suppressModelParameters: true,
    });
    this.logContextTrim(contextFit, options.model);

    const prompt = buildGrokPrompt(contextFit.messages);
    const cliModel = normalizeGrokCliModelForFlag(options.model);

    const debugOverrideEnabled = options.debugMode === true || isDebugAgentsEnabled();
    // The prompt goes via --prompt-file rather than an inline `-p` argv string:
    // OS argv limits (128 KiB per exec argument on Linux, ~32 KiB command lines
    // on Windows) kill the spawn once transcripts grow — reachable even under
    // the old 32k-token clamp, since it estimated chars while the OS counts
    // bytes (multibyte-heavy chats). Unique filename because parallel agent and
    // chat requests share the prompt dir; removed after the CLI exits. Keep
    // prompt files outside --cwd so the model's file tools cannot discover the
    // transcript by listing the CLI workspace.
    const agentFile = await getGrokAgentFile();
    const promptFile = join(GROK_PROMPT_DIR, `prompt-${randomUUID()}.txt`);
    await writeFile(promptFile, prompt, { encoding: "utf8", mode: 0o600 });
    const args = [
      "--no-auto-update",
      "--prompt-file",
      promptFile,
      // Streamed JSON reports real token use, cache reads included; plain output had only estimates. It also prints a
      // reasoning summary every few seconds while the model thinks, and each chunk of output renews the inactivity
      // timeout. The one-shot `json` format printed nothing until the answer was done, so a long reasoning pass looked
      // like a hung provider.
      "--output-format",
      "streaming-json",
      "--agent",
      agentFile,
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
    ];
    if (cliModel) args.push("-m", cliModel);
    const effort = this.shouldSendParameter(options, "reasoningEffort")
      ? grokCliReasoningEffort(cliModel, options.reasoningEffort)
      : null;
    if (effort) args.push("--reasoning-effort", effort);

    logger.debug(
      "[grok-subscription] running grok CLI model=%s effort=%s promptChars=%d maxContext=%d",
      cliModel || "(cli default)",
      effort ?? "(cli default)",
      prompt.length,
      maxContext,
    );
    logDebugOverride(debugOverrideEnabled, "[debug/grok-subscription] final prompt:\n%s", prompt);

    try {
      let result: GrokCliCommandResult;
      try {
        result = await withGrokRunDir((cwd) =>
          runGrokCliCommand([...args, "--cwd", cwd], {
            cwd,
            timeoutMs: GROK_REQUEST_TIMEOUT_MS,
            signal: options.signal,
            timeoutLabel: "request",
            inactivityTimeout: true,
          }),
        );
      } finally {
        await rm(promptFile, { force: true }).catch(() => {});
      }

      if (result.code !== 0) {
        const detail = compactGrokError(
          result.stderr,
          grokCliErrorOutput(result.stdout),
          `grok exited with code ${result.code ?? "unknown"}`,
        );
        if (cliModel && /unknown model id|couldn'?t set model|run `?grok models`?/i.test(detail)) {
          throw new Error(
            `Selected Grok CLI model "${cliModel}" is not available to this local CLI login. Click "Fetch Models from Grok CLI" and pick ${GROK_CLI_SAFE_HEADLESS_MODEL_ID} when it appears, or clear the model field to use the CLI default. Details: ${detail}`,
          );
        }
        if (/max turns reached/i.test(detail)) {
          throw new Error(
            `Grok CLI hit its headless turn limit after ${GROK_CLI_MAX_TURNS} turns. This usually happens when the CLI receives more context than the local subscription model can complete cleanly. Lower this connection's Max Context Window, leave the model blank, or select ${GROK_CLI_SAFE_HEADLESS_MODEL_ID}. Details: ${detail}`,
          );
        }
        throw new Error(
          `Grok CLI request failed: ${detail}. ${grokInstallHint()} HOME=${process.env.HOME ?? "unset"}.`,
        );
      }

      // A CLI that printed plain text instead still answers; its usage stays an estimate.
      const streamed = parseGrokCliStreamingResult(result.stdout);
      const text = (streamed ? streamed.text : stripAnsi(result.stdout)).trim();
      if (!text) {
        const detail = compactGrokError(result.stderr, grokCliErrorOutput(result.stdout), "empty response");
        throw new Error(`Grok CLI returned no content (${detail}).`);
      }

      // ponytail: the answer is still yielded whole once the CLI exits, so Grok replies don't stream into the chat.
      // Yielding the `text` deltas as they arrive would, but chatComplete() returns a partial reply rather than an
      // error when a stream fails after its first chunk; a CLI that fails mid-answer must still surface as an error.
      yield text;
      if (streamed?.usage) return streamed.usage;
      const completionTokens = estimateTextTokens(text);
      const promptTokens = estimateTextTokens(prompt);
      return {
        promptTokens,
        completionTokens,
        totalTokens: promptTokens + completionTokens,
        finishReason: "stop",
      };
    } catch (err) {
      // The caller logs the failure once; this names the model for debugging.
      logger.debug({ err }, "Grok CLI request failed for model %s", cliModel || "(cli default)");
      throw err;
    }
  }

  override async embed(_texts: string[], _model: string, _signal?: AbortSignal): Promise<number[][]> {
    throw new Error(
      "The Grok CLI (Subscription) provider does not support embeddings. Configure a separate embedding connection (OpenAI, Google, or local).",
    );
  }
}
