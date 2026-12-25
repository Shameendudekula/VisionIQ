import {defineConfig} from "@playwright/test";

import {web} from "./e2e/targets";

const args = ["--in-process-gpu", "--use-fake-device-for-media-stream"];
export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  retries: 0,
  timeout: 120_000,
  expect: {timeout: 12_000},
  use: {actionTimeout: 15_000, baseURL: web},
  projects: [
    {name: "workspace", grepInvert: /generated camera/, use: {launchOptions: {args}}},
    {name: "capture", grep: /generated camera/, use: {
      launchOptions: {args: [...args, "--use-fake-ui-for-media-stream"]}
    }}
  ],
  outputDir: "../.qa/test-results"
});
