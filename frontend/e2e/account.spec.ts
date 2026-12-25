import { expect, test } from "@playwright/test";
import { randomUUID } from "node:crypto";

test("account layouts fit narrow screens and respect reduced motion", async ({page}) => {
  await page.emulateMedia({reducedMotion: "reduce"});
  for (const width of [320, 390, 860, 1440]) {
    await page.setViewportSize({width, height: 800});
    for (const route of ["login", "register", "forgot", "resend", "verify", "reset"]) {
      await page.goto("/" + route);
      await expect(page.getByRole("heading", {level: 1})).toBeVisible();
      await expect(page.locator(".optic-beam")).toHaveCSS("animation-name", "none");
      await expect(page.locator(".account-body")).toHaveCSS("animation-name", "none");
      expect(await page.evaluate(() => document.documentElement.scrollWidth), route).toBeLessThanOrEqual(width);
    }
  }
});

test("login has a motion effect and an accessible password control", async ({page}) => {
  await page.emulateMedia({reducedMotion: "no-preference"});
  await page.goto("/login");
  await expect(page.locator(".optic-beam")).toHaveCSS("animation-name", "optical-scan");
  const input = page.getByLabel("Password", {exact: true});
  await input.fill(randomUUID());
  await page.getByRole("button", {name: "Show password"}).click();
  await expect(input).toHaveAttribute("type", "text");
  await page.getByRole("button", {name: "Hide password"}).click();
  await expect(input).toHaveAttribute("type", "password");
  await page.getByRole("link", {name: "Create an account"}).click();
  await expect(page).toHaveURL(/\/register$/);
});

test("signup shows the requested inbox and lets the user correct it", async ({page}) => {
  const email = randomUUID() + "@example.org";
  await page.goto("/register");
  await page.getByLabel("Email address").fill(email);
  await page.getByRole("button", {name: "Create account"}).click();
  await expect(page.getByRole("heading", {name: "Check your email"})).toBeVisible();
  await expect(page.getByRole("status")).toContainText("If the address");
  await expect(page.getByText(email)).toBeVisible();
  await expect(page.getByRole("link", {name:"Resend verification"})).toHaveAttribute("href", "/resend");
  await page.getByRole("button", {name: "Change email"}).click();
  await expect(page.getByLabel("Email address")).toHaveValue("");
});

test("one-time URL fragments are stripped from the verification and reset pages", async ({page}) => {
  for (const route of ["verify-email", "reset"]) {
    const marker = randomUUID();
    await page.goto("/" + route + "#token=" + marker);
    await expect(page).toHaveURL(route === "reset" ? /\/reset$/ : /\/verify$/);
    expect(await page.locator("body").innerText()).not.toContain(marker);
    await page.reload();
    await expect(page.locator("form").getByRole("alert")).toContainText("Open the link from your email");
  }
});
