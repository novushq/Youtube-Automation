/**
 * Programmatic Remotion renderer.
 *
 * Usage:
 *   node render.mjs --plan /path/to/execution_plan.json --output /path/to/final_output.mp4
 *
 * Environment:
 *   REMOTION_CONCURRENCY  - parallel render threads (default: CPU cores / 2)
 *   REMOTION_CRF          - H.264 CRF quality (default: 18, lower = bigger/better)
 */

import { bundle } from "@remotion/bundler";
import { renderMedia, selectComposition } from "@remotion/renderer";
import { readFileSync } from "fs";
import { resolve, dirname } from "path";
import { fileURLToPath } from "url";
import { createRequire } from "module";
import { parseArgs } from "util";

const __dirname = dirname(fileURLToPath(import.meta.url));

// ── CLI args ──────────────────────────────────────────────────────────────────
const { values: args } = parseArgs({
  options: {
    plan:   { type: "string" },
    output: { type: "string" },
    help:   { type: "boolean", short: "h", default: false },
  },
});

if (args.help || !args.plan || !args.output) {
  console.log(
    "Usage: node render.mjs --plan <execution_plan.json> --output <final_output.mp4>"
  );
  process.exit(args.help ? 0 : 1);
}

const planPath   = resolve(args.plan);
const outputPath = resolve(args.output);

// ── Load execution plan ───────────────────────────────────────────────────────
console.log(`[render] Loading plan: ${planPath}`);
const plan = JSON.parse(readFileSync(planPath, "utf-8"));

if (!plan.scenes || plan.scenes.length === 0) {
  console.error("[render] ERROR: execution_plan.json has no scenes");
  process.exit(1);
}

const totalAudioSec = plan.scenes.reduce(
  (acc, s) => acc + (s.audio_duration_sec || 5),
  0
);
console.log(
  `[render] ${plan.scenes.length} scenes | total audio: ${totalAudioSec.toFixed(1)}s`
);

// ── Static asset server root ──────────────────────────────────────────────────
// Remotion serves "static" files from the project root.
// Audio/image paths in execution_plan use absolute paths; we reference them
// via `static/<absolute-path>` in Scene.tsx. Remotion's webpack dev server
// handles this via the publicPath config.

const inputProps = { plan };

// ── Bundle ────────────────────────────────────────────────────────────────────
console.log("[render] Bundling Remotion composition...");
const serveUrl = await bundle({
  entryPoint: resolve(__dirname, "src/index.ts"),
  webpackOverride: (config) => {
    // Allow importing audio/image files from absolute paths outside project root
    config.resolve = config.resolve || {};
    config.resolve.symlinks = false;
    return config;
  },
  // Expose the filesystem root so absolute asset paths resolve
  publicDir: "/",
});
console.log(`[render] Bundle ready: ${serveUrl}`);

// ── Select composition ────────────────────────────────────────────────────────
const composition = await selectComposition({
  serveUrl,
  id: "YouTubeVideo",
  inputProps,
});
console.log(
  `[render] Composition: ${composition.durationInFrames} frames @ ${composition.fps}fps`
);

// ── Render ────────────────────────────────────────────────────────────────────
const concurrency = process.env.REMOTION_CONCURRENCY
  ? parseInt(process.env.REMOTION_CONCURRENCY)
  : Math.max(1, Math.floor((os?.cpus?.()?.length ?? 4) / 2));

console.log(`[render] Rendering to: ${outputPath}`);
await renderMedia({
  composition,
  serveUrl,
  codec: "h264",
  outputLocation: outputPath,
  inputProps,
  crf: parseInt(process.env.REMOTION_CRF ?? "18"),
  videoBitrate: undefined,
  onProgress: ({ progress }) => {
    process.stdout.write(`\r[render] Progress: ${(progress * 100).toFixed(1)}%  `);
  },
});

console.log(`\n[render] Done → ${outputPath}`);
process.exit(0);

// ── OS helper (not available in all ESM contexts) ─────────────────────────────
import os from "os";
