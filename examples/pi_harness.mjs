import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const workspace = path.resolve(process.env.TRAILRIG_WORKSPACE);
const gatewayUrl = process.env.OPENAI_BASE_URL;
const model = process.env.TRAILRIG_MODEL;
const instruction = process.env.TRAILRIG_TASK_INSTRUCTION;
const resultFile = process.env.TRAILRIG_RESULT_FILE;
const agentDir = path.join(workspace, ".trailrig-pi-agent");
fs.mkdirSync(agentDir, { recursive: true });

const temperature = process.env.TRAILRIG_PI_TEMPERATURE;
const modelConfig = {
  id: model,
  name: "TrailRig model",
  input: ["text"],
  reasoning: false,
  contextWindow: 32768,
  maxTokens: 4096,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
};
if (temperature) {
  modelConfig.samplingParams = { temperature: Number(temperature) };
}

const models = {
  $schema: "https://pi.dev/schemas/models.schema.json",
  providers: {
    trailrig: {
      name: "TrailRig Gateway",
      baseUrl: gatewayUrl,
      api: "openai-completions",
      apiKey: "$OPENAI_API_KEY",
      authHeader: true,
      headers: { "X-TrailRig-Session-ID": "$TRAILRIG_SESSION_ID" },
      compat: { supportsDeveloperRole: false, supportsStrictMode: false },
      models: [modelConfig],
    },
  },
};
fs.writeFileSync(
  path.join(agentDir, "models.json"),
  `${JSON.stringify(models, null, 2)}\n`,
);

const pi = process.env.PI_CLI || "pi";
const args = [
  "--provider",
  "trailrig",
  "--model",
  model,
  "--thinking",
  "off",
  "--tools",
  process.env.TRAILRIG_PI_TOOLS || "read,write,ls",
  "--no-session",
  "--no-extensions",
  "--no-skills",
  "--no-prompt-templates",
  "--no-themes",
  "--no-context-files",
  "--no-mcp",
  "--offline",
  "--print",
  instruction,
];
const processResult = spawnSync(pi, args, {
  cwd: workspace,
  env: {
    ...process.env,
    PI_CODING_AGENT_DIR: agentDir,
    PI_OFFLINE: "1",
    PI_TELEMETRY: "0",
  },
  encoding: "utf8",
});
if (processResult.stdout) process.stdout.write(processResult.stdout);
if (processResult.stderr) process.stderr.write(processResult.stderr);
fs.writeFileSync(
  resultFile,
  JSON.stringify({
    pi_exit_code: processResult.status,
    pi_stdout: processResult.stdout || "",
    pi_stderr: processResult.stderr || "",
  }),
);
process.exit(processResult.status ?? 1);

