import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { createRequire, syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";

// The Grok CLI takes `--reasoning-effort low|medium|high|xhigh`, but the provider never passed one, so a level chosen on
// a Grok connection was silently dropped. It now passes the level for Grok models that have one, and nothing when none
// is chosen or when the call asks for none (Advanced Memory's helper does), so the CLI keeps the model's default.
const directory = await mkdtemp(join(tmpdir(), "marinara-grok-effort-"));
process.env.DATA_DIR = directory;
process.env.MARINARA_ENV_FILE = join(directory, ".env");
process.env.LOG_LEVEL = "silent";
const { GrokSubscriptionProvider, grokCliReasoningEffort } =
  await import("../../../packages/server/src/services/llm/providers/grok-subscription.provider.js");
const { resolveAgentConnectionParameters } =
  await import("../../../packages/server/src/services/generation/agent-generation-parameters.js");
const { resolveGenerationProviderRuntime } =
  await import("../../../packages/server/src/services/generation/provider-generation-runtime.js");
const { resolveModelAccessPolicy } =
  await import("../../../packages/server/src/services/generation/model-access-policy.js");
const { relevantGenerationParameters, reasoningEffortChoices } =
  await import("../../../packages/shared/src/constants/generation-parameter-relevance.ts");

const childProcess = createRequire(import.meta.url)("node:child_process") as typeof import("node:child_process");
const originalSpawn = childProcess.spawn;
const spawned: string[][] = [];
const scratchDirectories = new Set<string>();
childProcess.spawn = ((command: string, args: string[], options: { cwd: string }) => {
  assert.equal(command, "grok", "the regression must never launch a real provider");
  spawned.push(args);
  scratchDirectories.add(options.cwd);
  const child = Object.assign(new EventEmitter(), {
    stdout: new EventEmitter(),
    stderr: new EventEmitter(),
    kill: () => true,
  });
  setImmediate(() => {
    child.stdout.emit("data", Buffer.from(`${JSON.stringify({ type: "text", data: "Done." })}\n`));
    child.emit("close", 0, null);
  });
  return child;
}) as unknown as typeof childProcess.spawn;
syncBuiltinESMExports();

const provider = new GrokSubscriptionProvider("", "");
/** The `--reasoning-effort` one request passed, or null when it passed none. */
async function sentEffort(model: string, options: Record<string, unknown> = {}) {
  const before = spawned.length;
  const result = await provider.chatComplete([{ role: "user", content: "Fixture" }], { model, ...options });
  assert.equal(result.content, "Done.");
  const args = spawned[before]!;
  const flag = args.indexOf("--reasoning-effort");
  return flag < 0 ? null : args[flag + 1]!;
}

try {
  assert.equal(grokCliReasoningEffort("grok-4.7", undefined), null);
  assert.equal(grokCliReasoningEffort("grok-4.7", "none"), null, "Off keeps the CLI default; Grok cannot turn it off");
  for (const level of ["low", "medium", "high", "xhigh"] as const)
    assert.equal(grokCliReasoningEffort("grok-4.7", level), level);
  assert.equal(grokCliReasoningEffort("grok-4.7", "max"), "xhigh", "max is the CLI's extra high");
  assert.equal(grokCliReasoningEffort("grok-4.7-build-fast", "xhigh"), "xhigh");
  assert.equal(grokCliReasoningEffort("grok-4.5", "xhigh"), "high", "Grok 4.5 has no extra high in the CLI");
  assert.equal(grokCliReasoningEffort("grok-composer-2.5-fast", "high"), null, "models without an effort get none");
  assert.equal(grokCliReasoningEffort("", "high"), null, "the CLI's default model gets none");

  assert.equal(await sentEffort("grok-4.7", { reasoningEffort: "low" }), "low");
  assert.equal(await sentEffort("grok-4.7", { reasoningEffort: "high" }), "high");
  assert.equal(await sentEffort("grok-4.6", { reasoningEffort: "xhigh" }), "xhigh");
  assert.equal(await sentEffort("grok-4.7"), null, "no level leaves the CLI default");
  assert.equal(await sentEffort("grok-4.7", { reasoningEffort: "none" }), null);
  assert.equal(
    await sentEffort("grok-4.7", { reasoningEffort: "low", enabledParameters: { reasoningEffort: false } }),
    null,
    "a switched-off Send leaves the CLI default",
  );
  assert.equal(await sentEffort("grok-composer-2.5-fast", { reasoningEffort: "low" }), null);

  // The connection editor offers the setting for Grok models that take it, with the CLI default as its empty choice.
  assert(relevantGenerationParameters({ provider: "grok_subscription", model: "grok-4.7" }).has("reasoningEffort"));
  assert(!relevantGenerationParameters({ provider: "grok_subscription", model: "" }).has("reasoningEffort"));
  assert(
    !relevantGenerationParameters({ provider: "grok_subscription", model: "grok-composer-2.5-fast" }).has(
      "reasoningEffort",
    ),
  );
  assert.deepEqual(
    reasoningEffortChoices({ provider: "grok_subscription", model: "grok-4.7" }).map((choice) => choice.label),
    [null, "low", "medium", "high", "xhigh"],
  );
  assert.deepEqual(reasoningEffortChoices({ provider: "grok_subscription", model: "grok-4.7" })[0], {
    value: null,
    label: null,
    kind: "default",
    providerDefault: "high",
  });
  assert.deepEqual(
    reasoningEffortChoices({ provider: "grok_subscription", model: "grok-4.5" }).map((choice) => choice.label),
    [null, "low", "medium", "high"],
  );

  // Agent and memory calls read the level saved on the connection; with none saved they carry no level of their own,
  // so Advanced Memory asks for "none" and the CLI keeps its default.
  const agent = (defaultParameters: unknown) =>
    resolveAgentConnectionParameters({ provider: "grok_subscription", model: "grok-4.7", defaultParameters }).generation
      .reasoning;
  assert.equal(agent(null), undefined);
  assert.equal(agent(JSON.stringify({ reasoningEffort: "medium" }))?.reasoningEffort, "medium");
  assert.equal(agent(JSON.stringify({ reasoningEffort: "maximum" }))?.reasoningEffort, "xhigh");

  // Like Codex, a Grok chat follows the effort only once the connection or the chat picks a level, so the built-in
  // Maximum, a preset's level or a scene's does not move existing Grok chats off the CLI's High.
  const model = "grok-4.7";
  const chatRuntime = (args: {
    connection?: Record<string, unknown> | null;
    chat?: Record<string, unknown> | null;
    scene?: boolean;
  }) =>
    resolveGenerationProviderRuntime({
      connectionId: "connection",
      connection: {
        provider: "grok_subscription",
        model,
        apiKey: "",
        defaultParameters: args.connection ? JSON.stringify(args.connection) : null,
      },
      baseUrl: "",
      chatMode: "roleplay",
      isSceneChat: !!args.scene,
      chatParameters: args.chat ?? null,
      managedParameterDefinitions: [],
      modelAccessPolicy: resolveModelAccessPolicy({ provider: "grok_subscription", model }),
      initial: {
        temperature: 1,
        maxTokens: 8192,
        topP: 1,
        topK: 0,
        minP: 0,
        frequencyPenalty: 0,
        presencePenalty: 0,
        showThoughts: true,
        reasoningEffort: "maximum",
        verbosity: null,
        serviceTier: null,
        assistantPrefill: "",
        assistantReasoningPrefill: "",
        customThinkingTags: [],
        customParameters: {},
        enabledParameters: undefined,
        stopSequences: [],
        effectiveMaxContext: undefined,
      },
    });
  const chatEffort = (args: Parameters<typeof chatRuntime>[0]) =>
    sentEffort(model, { reasoningEffort: chatRuntime(args).providerReasoningEffort });
  assert.equal(await chatEffort({}), null, "the built-in Maximum keeps the CLI default");
  assert.equal(chatRuntime({}).providerReasoningEffort, undefined, "the editor shows the provider default, not None");
  assert.equal(await chatEffort({ scene: true }), null, "scene chats keep the CLI default");
  assert.equal(await chatEffort({ connection: { reasoningEffort: null } }), null, "Default on the connection");
  assert.equal(await chatEffort({ connection: { reasoningEffort: "medium" } }), "medium");
  assert.equal(await chatEffort({ connection: { reasoningEffort: "maximum" } }), "xhigh");
  assert.equal(await chatEffort({ chat: { reasoningEffort: "low" } }), "low", "a chat's own level is sent");

  console.info("Grok CLI reasoning effort: levels, CLI default, Send switch and connection editor passed.");
} finally {
  childProcess.spawn = originalSpawn;
  syncBuiltinESMExports();
  for (const scratch of scratchDirectories) await rm(scratch, { recursive: true, force: true });
  await rm(directory, { recursive: true, force: true });
}
