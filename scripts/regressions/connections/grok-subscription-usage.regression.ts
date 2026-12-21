import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createRequire, syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";

// What Marinara asks of the Grok CLI and what it reads back: real token use from the streamed JSON result, no tools,
// none of the coding-agent setup in the home folder, none of the CLI's own coding-agent prompt, skill list or workspace
// message, and no session left behind in the CLI's home. A fake `grok` answers; no real CLI or model runs.
const directory = await mkdtemp(join(tmpdir(), "marinara-grok-usage-"));
process.env.DATA_DIR = directory;
process.env.GROK_HOME = join(directory, "grok-home");
process.env.MARINARA_ENV_FILE = join(directory, ".env");
process.env.LOG_LEVEL = "silent";
const { GrokSubscriptionProvider, parseGrokCliJsonResult, parseGrokCliStreamingResult } =
  await import("../../../packages/server/src/services/llm/providers/grok-subscription.provider.js");
const childProcess = createRequire(import.meta.url)("node:child_process") as typeof import("node:child_process");

// The result a real `grok -p --output-format json` printed for a 12.2k-token prompt whose start was cached.
const measured = {
  text: "Rule 9 names district 9.",
  stopReason: "end_turn",
  sessionId: "01a1faa5-337a-7d41-8bb0-cd91f137e741",
  usage: {
    input_tokens: 76,
    cache_read_input_tokens: 12160,
    cache_creation_input_tokens: 0,
    output_tokens: 125,
    reasoning_tokens: 117,
    total_tokens: 12361,
  },
};
// The same answer as `--output-format streaming-json` prints it, in the shapes a real run printed: the command list,
// reasoning and text deltas, a usage event for the model call (without the total), and the end event.
const streamed = (events: object[]) => events.map((event) => `${JSON.stringify(event)}\n`).join("");
const measuredStream = (stopReason = measured.stopReason) =>
  streamed([
    { type: "available_commands", tools: [], commands: ["compact", "context"] },
    { type: "thought", data: "Looking up rule 9" },
    { type: "thought", data: " in the transcript." },
    { type: "text", data: "Rule 9 names " },
    { type: "text", data: "district 9." },
    { type: "available_commands", tools: [], commands: ["compact", "context"] },
    { type: "usage", usage: { ...measured.usage, total_tokens: undefined }, signature: "opaque" },
    { type: "end", stopReason, sessionId: measured.sessionId, usage: measured.usage, num_turns: 1 },
  ]);

// The CLI keeps each run as a session in a folder named after its URL-encoded cwd, beside a prompt history. The user's
// own sessions and a parallel Marinara request live there too.
const sessionGroup = (cwd: string) => join(process.env.GROK_HOME!, "sessions", encodeURIComponent(cwd));
const storeSession = (cwd: string, sessionId: string) => {
  mkdirSync(join(sessionGroup(cwd), sessionId), { recursive: true });
  writeFileSync(join(sessionGroup(cwd), sessionId, "chat_history.jsonl"), '{"type":"user","content":"rule 9"}\n');
  writeFileSync(join(sessionGroup(cwd), "prompt_history.jsonl"), '{"prompt":"rule 9"}\n', { flag: "a" });
};
const userProject = join(directory, "user-project");
const parallelRequest = join(tmpdir(), "marinara-grok-cli-parallel");
storeSession(userProject, "01a1faa5-0000-7000-8000-000000000001");
storeSession(parallelRequest, "01a1faa5-0000-7000-8000-000000000002");

const calls: Array<{ args: string[]; env: NodeJS.ProcessEnv; cwd: string }> = [];
let stdout = "";
let exitCode = 0;
childProcess.spawn = ((command: string, args: string[], options: { env: NodeJS.ProcessEnv; cwd: string }) => {
  assert.equal(command, "grok", "the regression must never launch a real provider");
  calls.push({ args, env: options.env, cwd: options.cwd });
  assert.equal(args[args.indexOf("--cwd") + 1], options.cwd, "the CLI runs in the folder it is told about");
  assert.ok(existsSync(options.cwd), "the scratch cwd exists while the CLI runs");
  storeSession(options.cwd, measured.sessionId);
  const child = Object.assign(new EventEmitter(), {
    stdout: new EventEmitter(),
    stderr: new EventEmitter(),
    kill: () => true,
  });
  setImmediate(() => {
    child.stdout.emit("data", Buffer.from(stdout));
    child.emit("close", exitCode, null);
  });
  return child;
}) as unknown as typeof childProcess.spawn;
syncBuiltinESMExports();
const provider = new GrokSubscriptionProvider("", "");
const generate = () =>
  provider.chatComplete([{ role: "user", content: "Which district does rule 9 name?" }], {
    model: "grok-4.7",
    stream: true,
  });

try {
  // The end event's buckets: the prompt count includes cache reads and writes, as on OpenAI-compatible routes. These
  // are the numbers the one-shot JSON result gave for the same usage.
  assert.deepEqual(parseGrokCliStreamingResult(measuredStream()), {
    text: "Rule 9 names district 9.",
    usage: {
      promptTokens: 12236,
      completionTokens: 125,
      totalTokens: 12361,
      cachedPromptTokens: 12160,
      cacheWritePromptTokens: 0,
      completionReasoningTokens: 117,
      finishReason: "stop",
    },
  });
  assert.equal(parseGrokCliStreamingResult(measuredStream("max_tokens"))?.usage?.finishReason, "length");
  assert.equal(parseGrokCliStreamingResult("A plain reply."), null, "plain text is not a streamed result");
  assert.deepEqual(parseGrokCliStreamingResult(streamed([{ type: "text", data: "No usage" }])), { text: "No usage" });

  // The one-shot JSON envelope (`--output-format json`) gives the same buckets.
  assert.deepEqual(parseGrokCliJsonResult(JSON.stringify(measured)), parseGrokCliStreamingResult(measuredStream()));
  assert.equal(parseGrokCliJsonResult("A plain reply."), null, "plain text is not a JSON result");
  assert.deepEqual(parseGrokCliJsonResult('{"text":"No usage","stopReason":"end_turn","sessionId":"s"}'), {
    text: "No usage",
  });
  assert.equal(
    parseGrokCliJsonResult('Here is the object: {"text":"Hello","language":"en"}'),
    null,
    "a plain reply holding a JSON object with a text field is not the CLI's envelope",
  );

  stdout = measuredStream();
  const result = await generate();
  assert.equal(result.content, "Rule 9 names district 9.");
  assert.equal(result.usage?.cachedPromptTokens, 12160, "cache reads reach the usage");
  assert.equal(result.usage?.promptTokens, 12236);

  const { args, env } = calls.at(-1)!;
  const value = (flag: string) => args[args.indexOf(flag) + 1];
  assert.equal(value("--output-format"), "streaming-json", "reasoning summaries stream while the model thinks");
  assert.ok(args.includes("--verbatim"), "the prompt is sent as written");
  // Allowing one tool and removing it leaves none; the always-on MCP tools go too.
  assert.equal(value("--tools"), "read_file");
  assert.deepEqual(value("--disallowed-tools").split(","), [
    "read_file",
    "run_terminal_command",
    "search_tool",
    "use_tool",
  ]);
  for (const vendor of ["CLAUDE", "CURSOR"]) {
    for (const surface of ["SKILLS", "RULES", "AGENTS", "MCPS", "HOOKS"]) {
      assert.equal(env[`GROK_${vendor}_${surface}_ENABLED`], "false", `${vendor} ${surface} stay out of the request`);
    }
  }
  assert.equal(env.GROK_WORKFLOWS, "0", "the CLI's workflow list stays out of the request");

  // Sessions stay local and leave nothing behind: no writeback to code.grok.com, no copy in the CLI's search index, and
  // the run's session folder and scratch cwd go once the CLI exits. The user's sessions and a parallel run's stay.
  assert.equal(value("--storage-mode"), "local");
  assert.equal(env.GROK_SESSION_SEARCH, "0");
  const ran = calls.at(-1)!.cwd;
  assert.ok(ran.startsWith(join(tmpdir(), "marinara-grok-cli-")), "the scratch cwd is outside any checkout");
  assert.ok(!existsSync(sessionGroup(ran)), "the run's session and prompt history are removed");
  assert.ok(!existsSync(ran), "the scratch cwd is removed");
  assert.ok(existsSync(join(sessionGroup(userProject), "01a1faa5-0000-7000-8000-000000000001")));
  assert.ok(existsSync(join(sessionGroup(parallelRequest), "01a1faa5-0000-7000-8000-000000000002")));

  // The agent the CLI runs as: Marinara's prompt is the whole system prompt on every model, with no skill list, no
  // AGENTS.md files and no workspace message before the transcript.
  assert.ok(!args.includes("--system-prompt-override"), "the override only reached the CLI's default model");
  const agent = await readFile(value("--agent"), "utf8");
  const [, frontmatter = "", body = ""] = agent.split(/^---$/m);
  const fields = Object.fromEntries(
    frontmatter
      .trim()
      .split("\n")
      .map((line) => [line.slice(0, line.indexOf(":")), line.slice(line.indexOf(":") + 1).trim()]),
  );
  assert.equal(fields.promptMode, "full", "the agent's body replaces the CLI's coding-agent prompt");
  assert.equal(fields.discoverSkills, "false", "no skill list");
  assert.equal(fields.agents_md, "false", "no AGENTS.md files");
  assert.equal(fields.userMessageTemplate, '""', "no workspace details or account rules before the transcript");
  assert.match(body.trim(), /^You are Marinara Engine's one-shot chat completion backend\./);

  // A CLI that prints the one-shot JSON envelope instead still reports its usage.
  stdout = JSON.stringify(measured);
  const envelope = await generate();
  assert.equal(envelope.content, "Rule 9 names district 9.");
  assert.equal(envelope.usage?.cachedPromptTokens, 12160);

  // A CLI that prints plain text still answers, with estimated usage.
  stdout = "A plain reply.";
  const plain = await generate();
  assert.equal(plain.content, "A plain reply.");
  assert.equal(plain.usage?.cachedPromptTokens, undefined);
  assert.ok((plain.usage?.promptTokens ?? 0) > 0);
  assert.notEqual(calls.at(-1)!.cwd, ran, "each request runs in a cwd of its own");

  // A failed run quotes the CLI's error event, not the reasoning printed before it.
  stdout = streamed([
    { type: "thought", data: "Private reasoning" },
    { type: "error", message: "Couldn't set model 'grok-4.7': Invalid params: \"unknown model id\"." },
  ]);
  exitCode = 1;
  await assert.rejects(generate(), (error: Error) => {
    assert.match(error.message, /Selected Grok CLI model "grok-4\.7" is not available/);
    assert.match(error.message, /unknown model id/);
    assert.doesNotMatch(error.message, /Private reasoning|"type"/);
    return true;
  });
  assert.ok(!existsSync(sessionGroup(calls.at(-1)!.cwd)), "a failed run's session is removed too");
} finally {
  await rm(directory, { recursive: true, force: true });
}

console.log(
  "Grok CLI requests stream their result, carry no tools or home setup, leave no session behind, and their usage reports the CLI's cache reads.",
);
