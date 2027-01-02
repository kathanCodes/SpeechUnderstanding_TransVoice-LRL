import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import { RATE, evidence, signs } from "../mark.js";
import { ENOUGH, PATTERN } from "../pattern.js";

const reference = JSON.parse(await readFile(new URL("reference.json", import.meta.url), "utf8"));
const pattern = signs(PATTERN);

function samples(text) {
  const bytes = Buffer.from(text, "base64");
  const whole = new Int16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
  return Float32Array.from(whole, (value) => value / 32768);
}

test("the page finds the same evidence as the Python code", () => {
  for (const { samples: text, evidence: expected } of Object.values(reference)) {
    assert.ok(Math.abs(evidence(samples(text), pattern) - expected) < 1e-4);
  }
});

test("only the translation is above the limit", () => {
  assert.ok(reference.own.evidence > ENOUGH);
  assert.ok(reference.original.evidence < ENOUGH);
});

test("another key finds nothing", () => {
  const other = pattern.map((sign, i) => (i % 3 ? sign : -sign)).reverse();
  assert.ok(evidence(samples(reference.own.samples), other) < ENOUGH);
});

test("very short sound and silence give no evidence", () => {
  assert.equal(evidence(new Float32Array(RATE / 2), pattern), 0);
  assert.ok(evidence(new Float32Array(3 * RATE), pattern) < 1);
});
