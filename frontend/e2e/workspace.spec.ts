import {matchItem, namedMatch, stableBoxes} from "../src/lib/liveMatch";
import {makeClip} from "./clip";
import { expect, test, type Page } from "@playwright/test";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { countLiveTraffic, socketTransport, watchCamera } from "./live";
import { api, mail, uploadTarget, web } from "./targets";

async function openMail(page: Page, email: string, action: string) {
  let path = "";
  await expect.poll(async () => {
    const items = (await (await page.request.get(mail + "/messages?limit=100")).json()).messages;
    for (const item of items) {
      if (item.To[0].Address !== email)
        continue;
      const msg = await (await page.request.get(mail + "/message/" + item.ID)).json();
      path = msg.Text.split(/\s+/).find((s: string) => s.startsWith(web + "/" + action + "#")) || "";
      if (path)
        return true;
    }
    return false;
  }, { timeout: 20000 }).toBe(true);
  await page.goto(path);
}
async function finishRegistration(page:Page,password:string){
  await page.getByLabel("Display name").fill("Test user");
  await page.getByLabel("New password").fill(password);
  await page.getByRole("button",{name:"Verify and create account"}).click();
}
async function login(page: Page, email: string, password: string) {
  await page.goto("/login");
  await page.getByLabel("Email address").fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Workspace overview" })).toBeVisible();
}
async function account(page: Page) {
  const email = randomUUID() + "@example.org", password = randomUUID();
  await page.goto("/register");
  await page.getByLabel("Email address").fill(email);
  await expect(page.getByLabel(/Password/)).toHaveCount(0);
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByRole("status")).toContainText("If the address");
  await expect(page.getByRole("link",{name:"Open Mailpit"})).toHaveAttribute("href", new URL("/", mail).href);
  await openMail(page, email, "verify-email");
  await finishRegistration(page,password);
  await expect(page.getByText(/Email verified/)).toBeVisible();
  await login(page, email, password);
  return email;
}
async function upload(page: Page, video = false, offset = 0) {
  const encoded = await page.evaluate(async ({video, offset}) => {
    const c = document.createElement("canvas");
    c.width = 480;
    c.height = 360;
    const ctx = c.getContext("2d")!;
    function draw(i: number) {
      ctx.save();
      ctx.fillStyle = "#a5b2bf";
      ctx.fillRect(0, 0, 480, 360);
      ctx.translate(228 + i, 180);
      ctx.beginPath();
      ctx.arc(0, 0, 144, 0, 2 * Math.PI);
      ctx.fillStyle = "white";
      ctx.shadowBlur = 10;
      ctx.shadowOffsetY = 6;
      ctx.shadowColor = "#222";
      ctx.fill();
      ctx.shadowBlur = ctx.shadowOffsetY = 0;
      ctx.strokeStyle = "#151515";
      ctx.lineWidth = 12;
      ctx.stroke();
      ctx.fillStyle = "#111";
      ctx.font = "bold 24px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let j = 1; j <= 12; j++) {
        const a = j * Math.PI / 6;
        ctx.fillText("" + j, 112 * Math.sin(a), -112 * Math.cos(a));
      }
      ctx.beginPath();
      ctx.moveTo(-60, -40);
      ctx.lineTo(0, 0);
      ctx.lineTo(85, -55);
      ctx.lineWidth = 8;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(0, 0, 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    draw(offset);
    if (!video)
      return c.toDataURL();
    const stream = c.captureStream(10),
      recorder = new MediaRecorder(stream, { mimeType: "video/webm;codecs=vp8" }),
      parts: Blob[] = [];
    recorder.ondataavailable = e => parts.push(e.data);
    const stopped = new Promise<void>(resolve => recorder.onstop = () => resolve());
    recorder.start();
    for (let i = 0; i < 22; i++) {
      draw(i);
      await new Promise(r => setTimeout(r, 100));
    }
    recorder.stop();
    await stopped;
    stream.getTracks().forEach(t => t.stop());
    return new Promise<string>(resolve => { const reader = new FileReader(); reader.onload = () => resolve(String(reader.result)); reader.readAsDataURL(new Blob(parts, { type: "video/webm" })); });
  }, {video, offset});
  await page.getByLabel("Source file").setInputFiles({
    name: video ? "clock.webm" : "clock.png",
    mimeType: video ? "video/webm" : "image/png",
    buffer: Buffer.from(encoded.split(",")[1], "base64")
  });
  const uploaded = page.waitForResponse(response =>
    response.request().method() === "POST" &&
    response.url() === uploadTarget(video ? "/media/videos" : "/media/images"));
  await page.getByRole("button", { name: /Upload clock/ }).click();
  const response = await uploaded;
  expect(response.ok()).toBe(true);
  const saved = await response.json();
  await expect(page.getByLabel("Saved input")).toBeVisible();
  expect(await page.getByLabel("Saved input").inputValue()).toBe(saved.id);
}
async function run(page: Page, task: string) {
  const start = page.getByRole("button", { name: "Run " + task, exact: true });
  // On demand, the page may first start a scaled-to-zero runtime to learn what it can run.
  await expect(start).toBeEnabled({ timeout: 90000 });
  await start.click();
  await expect(page).toHaveURL(/\/jobs\/[a-f0-9-]{36}/);
  await expect(page.getByRole("status")).toHaveText("completed", { timeout: 85000 });
  const event = page.waitForEvent("download");
  await page.getByText("Export JSON").click();
  const job = JSON.parse(await readFile(await (await event).path(), "utf8"));
  expect(job.task).toBe(task);
  expect(job.duration_ms).toBeGreaterThan(0);
  const r = job.result;
  console.log(JSON.stringify({
    task,
    ms: job.duration_ms,
    top: r.predictions?.[0],
    detection: r.detections?.[0],
    score: r.score,
    regions: r.regions?.length,
    frames: r.frames?.length,
    tracks: r.unique,
    latency: r.runs?.map(({mean_ms, median_ms, p95_ms, fps}: {
      mean_ms: number; median_ms:number; p95_ms:number; fps:number;
    }) => ({mean_ms,median_ms,p95_ms,fps}))
  }));
  if (job.annotated_available) {
    const saved = page.waitForEvent("download");
    await page.getByRole("link", { name: /Download/ }).click();
    const data = await readFile(await (await saved).path());
    expect(data.length).toBeGreaterThan(300);
    expect(data.subarray(0, 3).toString("hex")).toBe(r.frames ? "474946" : "89504e");
  }
  return job;
}
test("local sign-in guidance, favicon and generic login rejection", async ({page}) => {
  const inbox = new URL("/", mail).href;
  await page.goto("/login");
  await expect(page.getByRole("link", {name: "Open Mailpit"})).toHaveAttribute("href", inbox);
  await expect(page.getByText(/latest verification email/)).toBeVisible();
  const icon = await page.request.get("/favicon.ico");
  expect(icon.status()).toBe(200);
  expect(icon.headers()["content-type"]).toContain("image/svg+xml");
  expect(await icon.text()).toContain("<svg");
  const decoded = await page.evaluate(async () => {
    const img = new Image();
    img.src = "/favicon.ico";
    await img.decode();
    return img.naturalWidth;
  });
  expect(decoded).toBeGreaterThan(0);
  await page.getByLabel("Email address").fill(randomUUID() + "@example.org");
  await page.getByLabel("Password", {exact: true}).fill(randomUUID());
  const rejected = page.waitForResponse(r => r.url() === api + "/auth/login" && r.request().method() === "POST");
  await page.getByRole("button", {name: "Sign in"}).click();
  expect((await rejected).status()).toBe(401);
  await expect(page.locator("form").getByRole("alert")).toHaveText("The email address or password is incorrect.");
  for (const path of ["/resend", "/forgot"]) {
    await page.goto(path);
    await expect(page.getByRole("link", {name: "Open Mailpit"})).toHaveAttribute("href", inbox);
  }
});

test("settings and reset", async ({ page }) => {
  const email = await account(page);
  await page.goto("/settings");
  await page.getByLabel("Display name").fill("Test user");
  await page.getByLabel("Theme").selectOption("light");
  await page.getByText("Save preferences").click();
  await expect(page.getByText("Preferences saved")).toBeVisible();
  await page.reload();
  await expect(page.getByLabel("Display name")).toHaveValue("Test user");
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await expect(page).toHaveURL(/login/);
  await page.goto("/forgot");
  await page.getByLabel("Email address").fill(email);
  await page.getByRole("button").click();
  await openMail(page, email, "reset");
  const password = randomUUID();
  await page.getByLabel("New password").fill(password);
  await page.getByRole("button", { name: "Reset password", exact: true }).click();
  await expect(page.getByText(/Password updated/)).toBeVisible();
  await login(page, email, password);
});
for (const task of ["segmentation", "anomaly", "classification", "detection", "comparison", "benchmark", "video", "tracking"]) {
  test(task, async ({ page }) => {
    await account(page);
    const video = ["video", "tracking"].includes(task);
    const path = video ? "/video" : task === "benchmark" ? "/performance" : task === "comparison" ? "/models" : "/images";
    await page.goto(path);
    await upload(page, video);
    if (task === "benchmark")
      await page.getByLabel("Model or method").selectOption("resnet50");
    if (path === "/images" || video)
      await page.getByRole("combobox", { name: "Task", exact: true }).selectOption(task);
    const job = await run(page, task), r = job.result;
    if (task === "classification") {
      expect(r.predictions).toHaveLength(5);
      await expect(page.getByRole("region", { name: "Classification results" }).getByRole("listitem")).toHaveCount(5);
    }
    if (task === "segmentation") {
      expect(r.regions.length).toBeGreaterThan(1);
      await page.getByRole("combobox", { name: "Region", exact: true }).selectOption({ index: 1 });
      await expect.poll(() => page.locator("canvas").evaluate((c: HTMLCanvasElement) => c.width)).toBe(480);
    }
    if (task === "anomaly")
      expect(r.anomalous).toBe(r.score >= job.threshold);
    if (task === "comparison")
      expect(r.runs).toHaveLength(2);
    if (task === "benchmark") {
      expect(r.runs[0].samples).toHaveLength(20);
      expect(r.runs[0].p95_ms).toBeGreaterThan(0);
    }
    if (task === "detection")
      expect(r.detections.some((d: {
        label: string;
      }) => d.label === "clock")).toBe(true);
    if (video) {
      expect(r.frames.length).toBeGreaterThan(1);
      expect(r.frames[1].time).toBeGreaterThan(0);
    }
    if (video) {
      await page.getByText("Create annotated WebM").click();
      await expect(page.getByText("Save WebM")).toBeVisible();
      await expect.poll(() => page.locator("video").evaluate((v: HTMLVideoElement) => v.videoWidth)).toBe(480);
      const saved = page.waitForEvent("download");
      await page.getByText("Save WebM").click();
      const bytes = await readFile(await (await saved).path());
      expect(bytes.subarray(0, 4).toString("hex")).toBe("1a45dfa3");
    }
    if(task==="detection" || video) {
      const event=page.waitForEvent("download");
      await page.getByText("Export all detections CSV").click();
      const csv=await readFile(await (await event).path(),"utf8");
      expect(csv).toContain("seconds,label,confidence,x1,y1,x2,y2,track_id");
      expect(csv).toContain('"clock"');
    }
    if (task==="tracking"){
      await expect(page.getByText(/Crossings across the clip/)).toBeVisible();
      await page.getByLabel(/Counting line/).fill("33");
      await expect(page.getByText(/Counting line · 33%/)).toBeVisible();
      const id=r.frames[0].detections[0].track;
      expect(Number.isInteger(id)).toBe(true);
      expect(id).toBeGreaterThan(0);
      for(const frame of r.frames)expect(frame.detections.some((d:{track:number})=>d.track===id)).toBe(true);
    }
    if (task === "tracking")
      expect(r.frames[1].detections.map((d: {
        track: number;
      }) => d.track)).toContain(r.frames[0].detections[0].track);
    await page.locator(".page-content").screenshot({ animations: "disabled", path: "../.qa/" + task + ".png" });
    await page.goto("/jobs?q=" + task);
    await page.getByRole("link", { name: new RegExp("#" + job.id + " ") }).click();
    await expect(page.getByRole("status")).toHaveText("completed");
    if (task === "detection") {
      await account(page);
      for (const path of ["/jobs/" + job.id, "/jobs/" + job.id + "/annotated", "/media/" + job.media_id + "/source"])
        expect((await page.request.get(api + path)).status()).toBe(404);
    }
  });
}
test.describe("generated camera", () => {
  test("camera", async ({ page, context }) => {
    await account(page);
    await context.grantPermissions(["camera"]);
    await page.goto("/live");
    const latencies:number[]=[],forwards:number[]=[],received:number[]=[];
    await page.evaluate(()=>{
      const output=document.querySelector('[role="status"]')!;
      new MutationObserver(()=>{
        const value=output.textContent?.match(/(\d+) ms end to end/);
        if(value)performance.measure("capture-to-canvas",{start:0,duration:Number(value[1])});
      }).observe(output,{childList:true,subtree:true,characterData:true});
    });
    await watchCamera(page,"detect",(result,elapsed)=>{
      forwards.push(result.inference_ms);
      latencies.push(elapsed);
      received.push(performance.now());
    });
    await page.getByText("Start camera").click();
    await expect(page.getByRole("status")).toContainText("FPS", { timeout: 45000 });
    await expect.poll(()=>received.length,{timeout:85000}).toBeGreaterThanOrEqual(62);
    const values=latencies.slice(2,62).sort((a,b)=>a-b);
    expect(values[0]).toBeGreaterThan(0);
    const status=await page.getByRole("status").textContent();
    await expect.poll(()=>page.evaluate(()=>performance.getEntriesByName("capture-to-canvas").length)).toBeGreaterThanOrEqual(62);
    const frames=(await page.evaluate(()=>performance.getEntriesByName("capture-to-canvas").map(v=>v.duration))).slice(2,62).sort((a,b)=>a-b);
    console.log(JSON.stringify({fixture:"Chromium generated video",transport:socketTransport?"websocket":"http",status,measured:60,
      fps:60000/(received[61]-received[1]),requestMedianMs:(values[29]+values[30])/2,requestP95Ms:values[56],
      endToEndMedianMs:(frames[29]+frames[30])/2,endToEndP95Ms:frames[56],
      meanInferenceMs:forwards.slice(2,62).reduce((a,b)=>a+b)/60}));
    expect(status).toContain("ms end to end");
    await page.getByText("Stop camera").click();
    expect(await page.locator("video").evaluate((v: HTMLVideoElement) => (v.srcObject as MediaStream).active)).toBe(false);
  });
});
test("camera unavailable", async ({ page, context }) => {
  await account(page);
  await context.grantPermissions([]);
  await page.goto("/live");
  await page.getByText("Start camera").click();
  await expect(page.getByRole("status")).toContainText("reconnect");
});
test("cancel then retry", async ({ page }) => {
  await account(page);
  await page.goto("/images");
  await upload(page);
  await page.getByRole("button", { name: "Run detection" }).click();
  const cancellation = page.waitForResponse(r =>
    r.request().method() === "POST" && new URL(r.url()).pathname.endsWith("/cancel"));
  await page.getByText("Cancel job").click();
  expect((await cancellation).status()).toBe(200);
  await expect(page.getByRole("status")).toHaveText("cancelled");
  const original = page.url();
  await page.getByText("Retry job").click();
  await expect(page.getByRole("status")).toHaveText("completed", { timeout: 45000 });
  expect(page.url()).not.toBe(original);
  await page.goto(original);
  await expect(page.getByRole("status")).toHaveText("cancelled");
});
test("responsive navigation and console", async ({ page }) => {
  const issues: string[] = [];
  page.on("pageerror", error => issues.push(error.name));
  page.on("console", message => {
    if (message.type() === "error")
      issues.push("console error");
  });
  page.on("response", response => {
    if (response.status() >= 400)
      issues.push(new URL(response.url()).pathname);
  });
  await account(page);
  const runtime = await page.request.get(api + "/runtime");
  expect(runtime.ok()).toBe(true);
  expect(await runtime.json()).toMatchObject({ paused: false, allowance_used: false });
  await page.setViewportSize({width:390,height:900});
  const menu = page.getByRole("button", {name: "Workspace menu"});
  await expect(menu).toHaveAttribute("aria-expanded", "false");
  await menu.click();
  const navigation = page.getByRole("navigation", {name:"Workspace"});
  await expect(navigation.getByRole("link")).toHaveCount(8);
  await navigation.getByRole("link", {name:"Video Lab"}).click();
  await expect(page).toHaveURL(/\/video$/);
  await expect(menu).toHaveAttribute("aria-expanded", "false");
  for (const width of [390, 820, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    for (const path of ["/", "/images", "/video", "/models", "/performance", "/jobs", "/settings", "/live"]) {
      await page.goto(path);
      await expect(page.locator("main h1")).toBeVisible();
      await page.evaluate(() => document.fonts.ready);
      await expect(page.locator(
        'input:not([id]):not([name]), select:not([id]):not([name]), textarea:not([id]):not([name])'
      ), path).toHaveCount(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth), path).toBeLessThanOrEqual(width);
      if (path === "/images" || path === "/")
        await page.screenshot({
          animations: "disabled",
          maskColor: "#0b1117",
          path: "../.qa/" + width + (path === "/" ? "home" : "lab") + ".png",
          mask: [page.locator(".profile-row")]
        });
    }
  }
  expect(issues).toEqual([]);
});
test("login throttle and protected routes", async ({ page }) => {
  await page.goto("/settings");
  await expect(page).toHaveURL(/login/);
  const email = randomUUID() + "@example.org";
  for (let i = 0; i < 16; i++) {
    const res = await page.request.post(api + "/auth/login", { headers:{Origin:web},data: { email, password: randomUUID() } });
    expect(res.status()).toBe(i === 15 ? 429 : 401);
  }
});

test("resend, session revocation, password change and synthetic account removal", async ({page,browser}) => {
  const email = randomUUID()+"@example.org";
  const first = randomUUID();
  await page.goto("/register");
  await page.getByLabel("Email address").fill(email);
  await expect(page.getByLabel(/Password/)).toHaveCount(0);
  await page.getByRole("button").click();
  await expect(page.getByRole("status")).toContainText("If the address");
  await page.goto("/resend");
  await page.getByLabel("Email address").fill(email);
  await page.getByRole("button").click();
  await expect(page.getByRole("status")).toContainText("If the address");
  await expect.poll(async () => {
    const body = await (await page.request.get(mail+"/messages?limit=100")).json();
    return body.messages.filter((m:{To:{Address:string}[]})=>m.To[0].Address===email).length;
  }).toBe(1); // The historical dispatcher coalesces requests within two minutes.
  await openMail(page,email,"verify-email");
  await finishRegistration(page,first);
  await expect(page.getByText(/Email verified/)).toBeVisible();
  await login(page,email,first);
  const remote=await browser.newPage({baseURL:web});
  try {
    await login(remote,email,first);
    await page.goto("/settings");
    await page.getByRole("button",{name:"Revoke"}).click();
    await expect(page.getByRole("button",{name:"Revoke"})).toHaveCount(0);
    expect((await remote.request.get(api+"/auth/me")).status()).toBe(401);
  } finally { await remote.close(); }
  const changed=randomUUID();
  await page.getByLabel("Current password").fill(first);
  await page.getByLabel("New password").fill(changed);
  await page.getByRole("button",{name:/Change password/}).click();
  await expect(page).toHaveURL(/login/);
  await login(page,email,changed);
  await page.goto("/settings");
  await page.getByLabel("Confirm password").fill(changed);
  page.once("dialog", dialog=>dialog.accept());
  await page.getByRole("button",{name:"Delete account"}).click();
  await expect(page).toHaveURL(/login/);
  expect((await page.request.get(api+"/auth/me")).status()).toBe(401);
});

test("reject spoofed image and delete synthetic media with results",async({page})=>{
  await account(page);
  await page.goto("/images");
  await page.getByLabel("Source file").setInputFiles({
    name:"spoof.png", mimeType:"image/png", buffer:Buffer.from("not an image")
  });
  await page.getByRole("button",{name:"Upload spoof.png"}).click();
  await expect(page.getByRole("main").getByRole("alert")).toContainText("Invalid or unsafe image");
  await upload(page);
  await page.getByRole("combobox",{name:"Task",exact:true}).selectOption("anomaly");
  const job=await run(page,"anomaly");
  await page.goto("/");
  await expect(page.getByRole("link",{name:/anomaly.*completed/})).toBeVisible();
  await page.goto("/images");
  page.once("dialog",dialog=>dialog.accept());
  await page.getByRole("button",{name:"Delete media"}).click();
  await expect(page.getByText("No inputs on this page.")).toBeVisible();
  expect((await page.request.get(api+"/jobs/"+job.id)).status()).toBe(404);
  expect((await page.request.get(api+"/jobs/"+job.id+"/annotated")).status()).toBe(404);
});

test("calibrate from five distinct normal examples",async({page})=>{
  await account(page);
  for(let i=0;i<5;i++){
    await page.goto("/images");
    if(i===1){
      // Hold the library refresh to prove submission cannot reuse the prior selection.
      await expect(page.getByLabel("Saved input")).toBeVisible();
      let release!:()=>void;
      const gate=new Promise<void>(resolve=>{release=resolve;});
      await page.route("**/media/images?video=*",async route=>{
        await gate;
        await route.continue();
      },{times:1});
      try { await upload(page,false,i*6); } finally { release(); }
    } else {
      await upload(page,false,i*6);
    }
    await page.getByRole("combobox",{name:"Task",exact:true}).selectOption("anomaly");
    await run(page,"anomaly");
  }
  await page.goto("/images");
  await page.getByRole("combobox",{name:"Task",exact:true}).selectOption("anomaly");
  await page.getByText("Calibrate with previous normal images").click();
  await page.getByText("Load reference results").click();
  const references=page.locator("[data-normal]");
  await expect(references).toHaveCount(5);
  for(const reference of await references.all())await reference.check();
  await page.getByRole("button",{name:"Set threshold"}).click();
  await expect(page.getByText(/5 images · P95/)).toBeVisible();
  const threshold=await page.getByRole("slider").inputValue();
  expect(await page.getByText(/5 images · P95/).textContent()).toContain(Number(threshold).toFixed(2));
});

test("generated camera WebSocket keeps live identities",async({page})=>{
  await account(page);
  await page.goto("/live");
  await page.evaluate(()=>{
    const c = document.createElement("canvas");
    c.width = 480;
    c.height = 360;
    const ctx = c.getContext("2d")!;
    function draw(i: number) {
      ctx.save();
      ctx.fillStyle = "#a5b2bf";
      ctx.fillRect(0, 0, 480, 360);
      ctx.translate(228 + i, 180);
      ctx.beginPath();
      ctx.arc(0, 0, 144, 0, 2 * Math.PI);
      ctx.fillStyle = "white";
      ctx.shadowBlur = 10;
      ctx.shadowOffsetY = 6;
      ctx.shadowColor = "#222";
      ctx.fill();
      ctx.shadowBlur = ctx.shadowOffsetY = 0;
      ctx.strokeStyle = "#151515";
      ctx.lineWidth = 12;
      ctx.stroke();
      ctx.fillStyle = "#111";
      ctx.font = "bold 24px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let j = 1; j <= 12; j++) {
        const a = j * Math.PI / 6;
        ctx.fillText("" + j, 112 * Math.sin(a), -112 * Math.cos(a));
      }
      ctx.beginPath();
      ctx.moveTo(-60, -40);
      ctx.lineTo(0, 0);
      ctx.lineTo(85, -55);
      ctx.lineWidth = 8;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(0, 0, 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    draw(0);

    // A real MediaStream generated from a numbered clock, without camera hardware.
    const stream=c.captureStream(10);
    const timer=setInterval(()=>draw(0),100);
    stream.getVideoTracks()[0].addEventListener("ended",()=>clearInterval(timer));
    Object.defineProperty(navigator.mediaDevices,"getUserMedia",{value:async()=>stream});
  });
  const ids:number[]=[];
  page.on("websocket", ws=>ws.on("framereceived",({payload})=>{
    if(typeof payload!=="string")return;
    const msg=JSON.parse(payload);
    if(msg.type==="result"){
      const clock=msg.detections.find((d:{label:string})=>d.label==="clock");
      if(clock)ids.push(clock.track_id);
    }
  }));
  await page.getByLabel("Track objects across frames").check();
  await page.getByText("Start camera").click();
  await expect(page.getByRole("status")).toContainText("FPS",{timeout:45000});
  await expect.poll(()=>ids.length,{timeout:25000}).toBeGreaterThanOrEqual(5);
  expect(ids[0]).toBeGreaterThan(0);
  expect(new Set(ids).size).toBe(1);
  await expect(page.getByText(/Unique tracks this session · clock 1/)).toBeVisible();
  await page.getByText("Stop camera").click();
  await expect(page.getByRole("status")).toHaveText("Stopped");
});

test("private MP4 archive, authenticated range and seeking",async({page})=>{
  await account(page);
  await page.goto("/video");
  const buffer=await makeClip(page);
  await page.getByLabel("Source file").setInputFiles({name:"seek.mp4",mimeType:"video/mp4",buffer});
  await page.getByText("Private video archive").click();
  await page.getByText("Save original container").click();
  await expect(page.getByText("Original stored privately.")).toBeVisible();
  const playback=page.getByLabel("Archived playback");
  await expect.poll(()=>playback.evaluate((v:HTMLVideoElement)=>v.duration)).toBeCloseTo(2);
  const original=await playback.evaluate((v:HTMLVideoElement)=>v.src);
  const range=await page.request.get(original,{headers:{Range:"bytes=0-99"}});
  expect(range.status()).toBe(206);
  expect((await range.body()).equals(buffer.subarray(0,100))).toBe(true);
  expect((await (await page.request.get(original)).body()).includes("private-clip-marker")).toBe(false);
  const pixel=await playback.evaluate(async (v:HTMLVideoElement)=>{
    v.currentTime=1.5;
    await new Promise<void>(resolve=>v.onseeked=()=>resolve());
    const c=document.createElement("canvas").getContext("2d")!;
    c.drawImage(v,0,0);
    return Array.from(c.getImageData(5,5,1,1).data);
  });
  expect(pixel[0]).toBeGreaterThan(180);
  expect(pixel[2]).toBeLessThan(80);
  await page.getByText("Discard selection").click();
  await page.getByText("Select for sampling").click();
  await page.getByRole("button",{name:"Upload seek.mp4"}).click();
  await expect(page.getByLabel("Saved input")).toBeVisible();
  page.once("dialog",d=>d.accept());
  await page.getByText("Delete original").click();
  await expect(page.getByText("Archived container deleted.")).toBeVisible();
  expect((await page.request.get(original)).status()).toBe(404);
});

test("saved contrast profile fit, reload, refit and analysis",async({page})=>{
  await account(page);
  for(let i=0;i<5;i++){
    await page.goto("/images");
    await upload(page,false,i*6);
  }
  async function profiles(){
    await page.goto("/images");
    await page.getByRole("combobox",{name:"Task",exact:true}).selectOption("anomaly");
    await page.getByText("Saved contrast profiles").click();
  }
  await profiles();
  const choices=page.locator("[data-reference]");
  await expect(choices).toHaveCount(5);
  for(const item of await choices.all())await item.check();
  await page.getByLabel("Profile name").fill("Reference clocks");
  await page.getByRole("button",{name:"Fit profile",exact:true}).click();
  const ready=page.getByText("Reference clocks · ready · 5 references");
  await expect(ready).toBeVisible({timeout:30000});
  await profiles();
  await expect(ready).toBeVisible();
  const refit=page.waitForResponse(r=>r.request().method()==="POST"&&r.url().endsWith("/refit"));
  await page.getByText("Refit profile").click();
  const refitted=await refit;
  expect(refitted.status()).toBe(202);
  const fitting=await refitted.json();
  await page.goto("/jobs/"+fitting.job.id);
  await expect(page.getByRole("heading",{name:"Reference calibration"})).toBeVisible({timeout:30000});
  await profiles();
  await expect(ready).toBeVisible({timeout:30000});
  await page.getByText("Save current threshold").click();
  await expect(page.getByText("Saved threshold · 0.50")).toBeVisible();
  await page.getByLabel("Rename profile").fill("Inspection clocks");
  await page.getByText("Save profile name").click();
  await expect(page.getByText("Inspection clocks · ready · 5 references")).toBeVisible();
  await upload(page,false,36);
  await expect(page.locator("[data-reference]")).toHaveCount(6);
  await page.getByText("Analyze selected input with profile").click();
  await expect(page.getByRole("status")).toHaveText("completed",{timeout:30000});

  await expect(page.getByText(/Saved profile · version 3/)).toBeVisible();
  await profiles();
  await page.getByText("Calibration history").click();
  await expect(page.getByText("Version 3 · threshold · succeeded")).toBeVisible();
  await expect(page.getByText("Version 1 · fit · succeeded")).toBeVisible();
  const link=page.getByText("Export profile");
  const response=await page.request.get((await link.getAttribute("href"))!);
  expect(response.headers()["content-disposition"]).toContain("attachment");
  const history=await response.json();
  expect(history.versions).toHaveLength(3);
  expect(history.inspections[0].version).toBe(3);
  expect(history.inspections[0].anomalous).toBe(history.inspections[0].score>=0.5);
  await expect(page.getByLabel("Ground truth")).toHaveCount(1);
  await expect(page.getByText("Evaluate labelled inspections")).toBeDisabled();
  await upload(page,false,48);
  await page.getByText("Analyze selected input with profile").click();
  await expect(page.getByRole("status")).toHaveText("completed",{timeout:30000});
  await profiles();
  await page.getByText("Calibration history").click();
  const labels=page.getByLabel("Ground truth");
  await expect(labels).toHaveCount(2);
  // Synthetic labels exercise arithmetic and the user interface only.
  await labels.nth(0).selectOption("normal");
  await labels.nth(1).selectOption("anomaly");
  await page.getByText("Evaluate labelled inspections").click();
  await expect(page.getByText(/Labelled examples 2 .*Accuracy .*Precision .*Recall .*Specificity .*F1/)).toBeVisible();
  const inspection=page.getByText("Export inspection").first();
  const exported=await page.request.get((await inspection.getAttribute("href"))!);
  expect(exported.headers()["content-disposition"]).toContain("attachment");
  expect((await exported.json()).analysis.params.profile_version).toBe(3);
  page.once("dialog",d=>d.accept());
  await page.getByText("Delete profile").click();
  await expect(page.locator("[data-profile]")).toHaveCount(0);
  expect((await page.request.get(api+"/anomaly-profiles/"+history.profile.id)).status()).toBe(404);
});


test("live matching rejects ambiguous, incomplete and weak examples", () => {
  const x = [1, 0, 0], y = [0, 1, 0], z = [0, 0, 1];
  const refs = ["wrapper", "tool"].flatMap((name, i) =>
    [0, 0.03, -0.03].map(angle => ({name, vector:
      i ? [Math.sin(angle), Math.cos(angle), 0] : [Math.cos(angle), Math.sin(angle), 0]})));
  expect(matchItem(x, refs)).toBeNull();
  const examples = [{name:"", vector:z}, ...refs];
  expect(matchItem(x, examples.slice(0, 3))).toBeNull();
  expect(matchItem(x, examples)?.name).toBe("wrapper");
  expect(matchItem(y, examples)?.name).toBe("tool");
  expect(matchItem(z, examples)).toBeNull();
  expect(matchItem([0.6, 0.8, 0], examples.slice(0, 4))).toBeNull();
  expect(matchItem(x, [...examples, {name:"", vector:[0.96, 0.28, 0]}])).toBeNull();
  expect(matchItem(x, [...examples, ...refs.slice(0,3).map(r=>({...r, name:"book"}))])).toBeNull();
});

test("live display requires consecutive detections of the same object", () => {
  const box = {label:"book", score:0.94, box:[0,0,50,50]};
  expect(stableBoxes([], [box])).toEqual([]);
  expect(stableBoxes([box], [{...box, label:"clock"}])).toEqual([]);
  expect(stableBoxes([box], [{...box, box:[100,100,150,150]}])).toEqual([]);
  expect(stableBoxes([box], [box, box])).toEqual([box]);
  expect(stableBoxes([{...box,track:2}], [{...box,track:3}])).toEqual([]);
  expect(stableBoxes([{...box,track:2}], [{...box,track:2}])).toHaveLength(1);
});

test("generated camera compares user items and clears references on stop", async ({page}) => {
  await account(page);
  await page.goto("/live");
  await expect(page.getByText("Supported labels (80)")).toBeVisible();
  await expect(page.getByRole("slider")).toHaveValue("0.75");
  await expect(page.getByLabel("Require two consecutive detections")).toBeChecked();
  await page.getByText("Match my items", {exact:true}).click();
  await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 360;
    const ctx = canvas.getContext("2d")!;
    function draw() {
      ctx.fillStyle = "#b4bac4";
      ctx.fillRect(0,0,480,360);
      ctx.save();
      const {fixture, angle} = document.body.dataset;
      ctx.translate(240,180);
      ctx.rotate(Number(angle || 0));
      if (fixture === "wrapper") {
        ctx.fillStyle="#50128d";
        ctx.fillRect(-107,-52,214,104);
        ctx.fillStyle="#bd84f8";
        for (let x=0;x<13;x+=3) {
          ctx.fillRect(-106+x,-51,2,102);
          ctx.fillRect(94+x,-51,2,102);
        }
        ctx.fillStyle="#f1ca49";
        ctx.font="bold 29px sans-serif";
        ctx.fillText("COCOA",-57,10);
      } else if (fixture === "tool") {
        ctx.lineWidth=11;
        ctx.strokeStyle="#2b3441";
        ctx.beginPath();
        ctx.moveTo(-26,-98);
        ctx.lineTo(-2,99);
        ctx.lineTo(27,-98);
        ctx.stroke();
        ctx.lineWidth=4;
        ctx.strokeStyle="#f8f8fd";
        ctx.stroke();
      } else if (fixture === "book") {
        ctx.fillStyle="#601c22";
        ctx.fillRect(-74,-104,148,208);
        ctx.fillStyle="#fff6dc";
        ctx.fillRect(-60,84,135,15);
        ctx.fillText("Volume I",-23,0);
      } else if (fixture === "brush") {
        ctx.fillStyle="#1d5fb3";
        ctx.fillRect(-6,-100,12,206);
        ctx.fillStyle="#f4f4f4";
        for(let y=-98;y<-50;y+=5) ctx.fillRect(6,y,23,4);
      } else if (fixture === "other") {
        ctx.fillStyle="#e75409";
        ctx.beginPath();
        ctx.arc(0,0,70,0,Math.PI*2);
        ctx.fill();
      }
      ctx.restore();
    }
    draw();
    const stream=canvas.captureStream(12);
    const timer=setInterval(draw,80);
    Object.defineProperty(navigator.mediaDevices,"getUserMedia",{value:async()=>stream});
    stream.getVideoTracks()[0].addEventListener("ended",()=>clearInterval(timer));
  });
  let processed=0;
  await watchCamera(page,"match",result=>{
    expect(result.embedding).toHaveLength(2048);
    processed++;
  });
  async function scene(fixture:string, angle=0) {
    await page.evaluate(({fixture, angle}) => {
      Object.assign(document.body.dataset, {fixture,angle:String(angle)});
    }, {fixture,angle});
    const old = processed;
    await expect.poll(()=>processed, {timeout:16000}).toBeGreaterThanOrEqual(old+4);
  }
  await page.getByText("Start camera").click();
  const negative=page.getByText("Save background or negative");
  await expect(negative).toBeVisible({timeout:45000});
  await negative.click();
  await expect(page.getByText("Background / negatives · 1 views")).toBeVisible();
  for (const name of ["wrapper", "tool"]) {
    await page.getByLabel("Item name").fill(name);
    let count=0;
    for(const angle of [-0.09,0,0.09]){
      await scene(name,angle);
      await page.getByText("Save item view").click();
      await expect(page.getByText(name+" · "+(++count)+" views")).toBeVisible();
    }
  }
  for(const name of ["wrapper","tool","empty","book","brush","other"]) {
    await scene(name,0.045);
    const expected = ["wrapper","tool"].includes(name) ? "Possible match · "+name : "No clear match";
    await expect(page.getByRole("heading",{name:expected})).toBeVisible();
    console.log("Generated scene", name, await page.getByRole("region",{name:"Item examples"}).getByRole("heading").innerText());
  }
  await page.getByRole("button",{name:"Remove tool"}).click();
  await expect(page.getByText("tool · 3 views")).toHaveCount(0);
  await page.getByText("Stop camera").click();
  await expect(page.getByRole("region",{name:"Item examples"})).toHaveCount(0);
  await expect(page.getByRole("status")).toHaveText("Stopped");
});

test("live readiness checks protect camera access and distinguish services", async ({page}) => {
  await account(page);
  await page.addInitScript(() => {
    Object.defineProperty(navigator.mediaDevices, "getUserMedia", {value: async () => {
      document.body.dataset.cameraRequested = "yes";
      throw new DOMException("Permission denied", "NotAllowedError");
    }});
  });
  const traffic = countLiveTraffic(page);
  await page.route(api + "/models", route => route.fulfill({json: []}));
  await page.goto("/live");
  const start = page.getByRole("button", {name: "Start camera"});
  const status = page.getByRole("status");
  await start.click();
  await expect(status).toContainText("Faster R-CNN is missing");
  await expect(status).not.toContainText("permissions");
  await expect(page.getByRole("link", {name: "Open Model Lab"})).toBeVisible();
  await page.getByText("Match my items", {exact:true}).click();
  await start.click();
  await expect(status).toContainText("ResNet-50 is missing");
  await page.unroute(api + "/models");
  await page.route(api + "/system/workers", route => route.fulfill({
    json: {status_available:true, workers:[{role:"jobs",models:[]}]}
  }));
  await start.click();
  await expect(status).toContainText("Live inference is unavailable");
  await page.getByText("Detect common objects", {exact:true}).click();
  await page.getByLabel("Track objects across frames").check();
  await start.click();
  await expect(status).toContainText("Tracking is unavailable");
  expect(await page.locator("body").getAttribute("data-camera-requested")).toBeNull();
  await page.unroute(api + "/system/workers");
  await start.click();
  await expect(status).toContainText("permissions");
  await expect(page.locator("body")).toHaveAttribute("data-camera-requested", "yes");
  expect(traffic).toEqual({frames: 0, sockets: 0});
});

test("live focus animation respects motion preferences and narrow screens", async ({page}) => {
  await account(page);
  await page.emulateMedia({reducedMotion:"no-preference"});
  await page.goto("/live");
  const ring = page.locator(".focus-ring").first();
  await expect(ring).toBeVisible();
  const motion = () => ring.evaluate(node => getComputedStyle(node, "::before").animationName);
  expect(await motion()).toBe("studio-lock");
  await page.emulateMedia({reducedMotion:"reduce"});
  await expect.poll(motion).toBe("none");
  for (const width of [320,390,768,1440]) {
    await page.setViewportSize({width,height:900});
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (width === 390 || width === 1440)
      await page.screenshot({path:"../.qa/live-"+width+".png", fullPage:true, animations:"disabled",
        mask:[page.locator(".profile-row")]});
  }
});

test("named live targets require two strong, unambiguous frames", () => {
  const vote = {label:"sunscreen", score:.51, margin:.42};
  expect(namedMatch(" SUNSCREEN ",vote,vote)).toBe(true);
  expect(namedMatch("sunscreen",undefined,vote)).toBe(false);
  expect(namedMatch("sunscreen",{...vote,margin:.04},vote)).toBe(false);
  expect(namedMatch("sunscreen",vote,{...vote,score:.23})).toBe(false);
  expect(namedMatch("headset",vote,vote)).toBe(false);
  expect(namedMatch("sunscreen",vote,{...vote,label:"lotion"})).toBe(false);
});

test("generated camera checks a sunscreen target and learns a headset", async ({page}) => {
  await account(page);
  await page.goto("/live");
  await page.getByText("Match my items",{exact:true}).click();
  await page.evaluate(() => {
    const source = document.createElement("canvas");
    source.width = source.height = 416;
    const ctx = source.getContext("2d")!;
    function draw() {
      const {fixture, angle} = document.body.dataset;
      ctx.save();
      ctx.translate(208,208);
      ctx.rotate(Number(angle || 0));
      ctx.translate(-240,-180);
      ctx.fillStyle = "#a5b2bf";
      ctx.fillRect(-240,-180,960,720);
      if (fixture === "tube") {
        ctx.fillStyle = "#fe9221";
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(174,40); ctx.lineTo(306,40);
        ctx.lineTo(281,287); ctx.lineTo(199,287);
        ctx.closePath(); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "white";
        ctx.fillRect(200,286,80,34);
        ctx.fillStyle = "#ffe65a";
        ctx.beginPath(); ctx.arc(240,130,34,0,Math.PI*2); ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.font = "bold 24px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("SPF 50",240,209);
      } else if (fixture === "headset") {
        ctx.strokeStyle = "#252535"; ctx.lineWidth = 22;
        ctx.beginPath(); ctx.arc(240,180,118,Math.PI,2*Math.PI); ctx.stroke();
        for (const x of [136,344]) {
          ctx.fillStyle = "#15151f"; ctx.strokeStyle = "#414155"; ctx.lineWidth = 10;
          ctx.beginPath(); ctx.roundRect(x-32,171,64,116,24); ctx.fill(); ctx.stroke();
        }
      }
      ctx.restore();
    }
    draw();
    const stream=source.captureStream(12);
    const timer=setInterval(draw,80);
    Object.defineProperty(navigator.mediaDevices,"getUserMedia",{value:async()=>stream});
    stream.getVideoTracks()[0].addEventListener("ended",()=>clearInterval(timer));
  });
  let frames=0;
  await watchCamera(page,"match",()=>frames++);
  async function scene(fixture:string,angle=0) {
    await page.evaluate(({fixture,angle}) => {
      Object.assign(document.body.dataset,{fixture,angle:String(angle)});
    },{fixture,angle});
    const before=frames;
    await expect.poll(()=>frames,{timeout:16000}).toBeGreaterThanOrEqual(before+4);
  }
  await page.getByText("Start camera").click();
  const name=page.getByLabel("Item name");
  await expect(name).toBeVisible({timeout:45000});
  await name.fill("sunscreen");
  await expect(page.getByText(/Looking for sunscreen/)).toBeVisible();
  await scene("tube");
  await expect(page.getByRole("heading",{name:"Possible match · sunscreen"})).toBeVisible();
  await scene("headset");
  await expect(page.getByText(/Looking for sunscreen/)).toBeVisible();
  await name.fill("headset");
  await expect(page.getByText(/This name needs examples/)).toBeVisible();
  await scene("empty");
  await page.getByText("Save background or negative").click();
  for (const angle of [-.10,0,.10]) {
    await scene("headset",angle);
    await page.getByText("Save item view").click();
  }
  await expect(page.getByText("headset · 3 views")).toBeVisible();
  await scene("headset",.05);
  await expect(page.getByRole("heading",{name:"Possible match · headset"})).toBeVisible();
  await scene("tube");
  await expect(page.getByRole("heading",{name:"No clear match"})).toBeVisible();
  await page.getByText("Stop camera").click();
  await expect(name).toHaveCount(0);
});

test("generated camera uses the trained region classifier separately", async ({page}) => {
  await account(page);
  await page.goto("/live");
  await page.getByText("Trained objects", {exact:true}).click();
  await expect(page.getByText(/84 categories trained on generated drawings/)).toBeVisible();
  await expect(page.getByText("Supported labels (84)")).toBeVisible();
  await expect(page.getByRole("slider")).toHaveCount(0);
  await expect(page.getByText("Track objects across frames")).toHaveCount(0);
  await page.evaluate(()=>{
      const output=document.querySelector('[role="status"]')!;
      new MutationObserver(()=>{
        const value=output.textContent?.match(/(\d+) ms end to end/);
        if(value)performance.measure("trained-frame",{start:0,duration:Number(value[1])});
      }).observe(output,{childList:true,subtree:true,characterData:true});
    });
  const received:number[] = [];
  const results:{inference_ms:number;count?:number;detections:unknown[]}[] = [];
  const thresholds:number[] = [];
  await watchCamera(page, "trained", result => {
    received.push(performance.now());
    results.push(result);
  }, threshold => thresholds.push(threshold));
  await page.getByText("Start camera").click();
  await expect.poll(() => results.length, {timeout:45000}).toBeGreaterThan(0);
  expect(thresholds).toEqual([0]);
  expect(results[0].inference_ms).toBeGreaterThan(0);
  expect(results[0].count).toBe(results[0].detections.length);
  await expect(page.getByRole("status")).toContainText("FPS", {timeout:45000});
  await expect.poll(() => page.evaluate(() => performance.getEntriesByName("trained-frame").length),
    {timeout:85000}).toBeGreaterThanOrEqual(62);
  expect(received.length).toBeGreaterThanOrEqual(62);
  const frames = (await page.evaluate(() => performance.getEntriesByName("trained-frame")
    .map(v => v.duration))).slice(2,62).sort((a,b) => a-b);
  console.log(JSON.stringify({fixture:"Chromium generated video trained", measured:60,
    fps:60000/(received[61]-received[1]),endToEndMedianMs:(frames[29]+frames[30])/2,endToEndP95Ms:frames[56]}));
  await expect(page.locator(".studio-results")).not.toContainText("%");
  await page.getByText("Stop camera").click();
  await page.getByText("Detect common objects", {exact:true}).click();
  await expect(page.getByText("Supported labels (80)")).toBeVisible();
  await expect(page.getByRole("slider")).toHaveValue("0.75");
});
