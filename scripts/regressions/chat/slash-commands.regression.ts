// Slash commands: which quick posts run as commands, the arguments of a targeted hide and of /rewrite, the messages
// /rewrite covers, and the completions offered, including commands that need a capability package.
import assert from "node:assert/strict";
import {
  getSlashCompletions,
  matchSlashCommand,
  parseRewriteArguments,
  parseTargetedHideArguments,
  selectRewriteMessageIds,
  shouldExecuteQuickPostAsCommand,
} from "../../../packages/client/src/lib/slash-commands.js";

assert.equal(shouldExecuteQuickPostAsCommand("/illustrate"), true);
assert.equal(shouldExecuteQuickPostAsCommand("  /roll 1d20  "), true);
assert.equal(shouldExecuteQuickPostAsCommand("/not-a-real-command"), false);
assert.deepEqual(parseTargetedHideArguments("34-40", "roleplay"), {
  kind: "global",
  indices: [34, 35, 36, 37, 38, 39, 40],
});
assert.deepEqual(
  parseTargetedHideArguments('"Lady Maria" 12,18-20', "roleplay", [
    { id: "maria", name: "Lady Maria" },
    { id: "maukie", name: "Maukie" },
  ]),
  {
    kind: "targeted",
    character: { id: "maria", name: "Lady Maria" },
    indices: [12, 18, 19, 20],
  },
);
assert.deepEqual(
  parseTargetedHideArguments("mau 34", "roleplay", [
    { id: "maukie", name: "Maukie" },
    { id: "maurice", name: "Maurice" },
  ]),
  { kind: "error", reason: "ambiguous", targetName: "mau" },
);
const noCapabilityPackages = new Set<string>();
const illustratorCapabilityPackages = new Set(["illustrator"]);
const roleplayCommandsWithoutIllustrator = getSlashCompletions("/", {
  mode: "roleplay",
  availableCapabilityIds: noCapabilityPackages,
});
assert.equal(roleplayCommandsWithoutIllustrator[0]?.name, "help");
assert.equal(
  roleplayCommandsWithoutIllustrator.some((command) => command.name === "illustrate"),
  false,
);
assert.equal(
  roleplayCommandsWithoutIllustrator.some((command) => command.name === "selfie"),
  false,
);
assert.equal(
  getSlashCompletions("/", {
    mode: "roleplay",
    availableCapabilityIds: illustratorCapabilityPackages,
  }).some((command) => command.name === "illustrate"),
  true,
);
assert.equal(
  getSlashCompletions("/", {
    mode: "conversation",
    availableCapabilityIds: illustratorCapabilityPackages,
  }).some((command) => command.name === "selfie"),
  true,
);
assert.equal(
  getSlashCompletions("/", {
    mode: "conversation",
    availableCapabilityIds: illustratorCapabilityPackages,
  }).some((command) => command.name === "illustrate"),
  false,
);
assert.equal(
  matchSlashCommand("/illustrate", {
    mode: "roleplay",
    availableCapabilityIds: noCapabilityPackages,
  }),
  null,
);
assert.equal(
  matchSlashCommand("/illustrate", {
    mode: "roleplay",
    availableCapabilityIds: illustratorCapabilityPackages,
  })?.command.name,
  "illustrate",
);
assert.equal(
  shouldExecuteQuickPostAsCommand("/selfie", {
    mode: "conversation",
    availableCapabilityIds: noCapabilityPackages,
  }),
  false,
);

// /rewrite: a leading number is a count of recent messages, a leading range uses message numbers, no number lets
// the model pick, and "undo" alone takes the latest rewrite back. A number or range alone has no instruction.
assert.deepEqual(parseRewriteArguments("10 make her colder"), {
  kind: "rewrite",
  target: { kind: "last", count: 10 },
  instruction: "make her colder",
});
assert.deepEqual(parseRewriteArguments(" 20-12  move it to night "), {
  kind: "rewrite",
  target: { kind: "range", start: 12, end: 20 },
  instruction: "move it to night",
});
assert.deepEqual(parseRewriteArguments("add more description"), {
  kind: "rewrite",
  target: { kind: "auto" },
  instruction: "add more description",
});
assert.deepEqual(parseRewriteArguments(" Undo "), { kind: "undo" });
assert.deepEqual(parseRewriteArguments("undo the fight"), {
  kind: "rewrite",
  target: { kind: "auto" },
  instruction: "undo the fight",
});
for (const usage of ["", "  ", "10", "3-8", "0 colder", "0-4 colder"]) {
  assert.equal(parseRewriteArguments(usage), null, `"${usage}" is a usage error`);
}
const rewriteChat = [
  { id: "m1", role: "user" },
  { id: "m2", role: "assistant" },
  { id: "m3", role: "system" },
  { id: "m4", role: "narrator" },
  { id: "m5", role: "user" },
];
assert.deepEqual(selectRewriteMessageIds(rewriteChat, { kind: "last", count: 3 }), { ids: ["m2", "m4", "m5"] });
assert.deepEqual(selectRewriteMessageIds(rewriteChat, { kind: "last", count: 99 }), {
  ids: ["m1", "m2", "m4", "m5"],
});
assert.deepEqual(selectRewriteMessageIds(rewriteChat, { kind: "range", start: 2, end: 4 }), { ids: ["m2", "m4"] });
assert.deepEqual(selectRewriteMessageIds(rewriteChat, { kind: "range", start: 4, end: 6 }), { outOfRange: 6 });
assert.equal(matchSlashCommand("/rewrite 5 shorter", { mode: "roleplay" })?.command.name, "rewrite");
assert.equal(matchSlashCommand("/rewrite 5 shorter", { mode: "conversation" }), null, "/rewrite is Roleplay only");
