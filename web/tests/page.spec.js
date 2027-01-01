import { readFile } from "node:fs/promises";

import { AxeBuilder } from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const examples = JSON.parse(await readFile(new URL("../examples.json", import.meta.url), "utf8"));
const [first] = examples;
const NAMES = { asm: "Assamese", ory: "Odia", hin: "Hindi" };
const title = ({ from, to }) => `${NAMES[from]} → ${NAMES[to]}`;

test.beforeEach(async ({ page }) => {
  page.problems = [];
  page.on("console", (message) => message.type() === "error" && page.problems.push(message.text()));
  page.on("pageerror", (error) => page.problems.push(error.message));
  await page.goto("/");
  await expect(page.locator("#pair")).toBeVisible();
});

test.afterEach(({ page }) => {
  expect(page.problems).toEqual([]);
});

const playing = (page, name) => page.getByRole("button", { name: `Pause the ${name}` });
const position = (page, name) =>
  page.getByRole("slider", { name: `Position in the ${name}` }).evaluate((input) => Number(input.value));

test("every example shows its texts", async ({ page }) => {
  for (const example of examples) {
    await page.getByRole("radio", { name: title(example) }).check();
    await page.getByRole("radio", { name: example.english }).check();
    await expect(page.locator("#original h3")).toContainText(NAMES[example.from]);
    await expect(page.locator("[data-said]")).toHaveText(example.said);
    await expect(page.locator("[data-heard]")).toHaveText(example.heard);
    await expect(page.locator("[data-translation]")).toHaveText(example.translation);
  }
});

test("the recording and the translation can be played, one at a time", async ({ page }) => {
  await page.getByRole("button", { name: "Play the recording" }).click();
  await expect(playing(page, "recording")).toBeVisible();
  await expect.poll(() => position(page, "recording")).toBeGreaterThan(0.2);
  await page.getByRole("button", { name: "Play the translation" }).click();
  await expect(playing(page, "translation")).toBeVisible();
  await expect(page.getByRole("button", { name: "Play the recording" })).toBeVisible();
});

test("the voice can be changed while it speaks", async ({ page }) => {
  await page.getByRole("button", { name: "Play the translation" }).click();
  await expect.poll(() => position(page, "translation")).toBeGreaterThan(0.5);
  const before = await position(page, "translation");
  await page.getByRole("radio", { name: "Standard" }).check();
  await expect(page.locator("[data-similarity]")).toContainText(first.similarity.standard.toFixed(2));
  await expect(playing(page, "translation")).toBeVisible();
  await expect.poll(() => position(page, "translation")).toBeGreaterThan(before);
});

test("the mark is found in the translation and not in the recording", async ({ page }) => {
  await page.getByRole("button", { name: "Check the translation" }).click();
  await expect(page.locator("#verdict")).toContainText("The translation: synthetic.");
  await page.getByRole("radio", { name: "Standard" }).check();
  await page.getByRole("button", { name: "Check the translation" }).click();
  await expect(page.locator("#verdict")).toContainText("The translation: synthetic.");
  await page.getByRole("button", { name: "Check the recording" }).click();
  await expect(page.locator("#verdict")).toContainText("The recording: no mark found.");
});

test("any file can be checked", async ({ page }) => {
  const file = (name) => new URL(`../sounds/${first.name}-${name}.mp3`, import.meta.url).pathname;
  await page.locator("#file").setInputFiles(file("own"));
  await expect(page.locator("#verdict")).toContainText(`${first.name}-own.mp3: synthetic.`);
  await page.locator("#file").setInputFiles({
    name: "notes.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("no sound"),
  });
  await expect(page.locator("#verdict")).toContainText("can’t be read as sound");
});

test("a missing list of examples is reported", async ({ page }) => {
  await page.route("**/examples.json", (route) => route.fulfill({ status: 404 }));
  await page.reload();
  await expect(page.getByRole("alert")).toContainText("could not be loaded");
  expect(page.problems).not.toEqual([]);
  page.problems = [];
});

test("the page is accessible and nothing sticks out", async ({ page }) => {
  await page.getByRole("button", { name: "Check the translation" }).click();
  await expect(page.locator("#verdict .meter")).toBeVisible();
  for (const colorScheme of ["light", "dark"]) {
    await page.emulateMedia({ colorScheme });
    const { violations } = await new AxeBuilder({ page }).analyze();
    expect(violations.map(({ id, nodes }) => `${id}: ${nodes[0].html}`)).toEqual([]);
  }
  const wider = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(wider).toBeLessThanOrEqual(0);
});
