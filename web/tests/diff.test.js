import assert from "node:assert/strict";
import test from "node:test";

import { compare } from "../diff.js";

const wrong = (said, heard) =>
  compare(said, heard)
    .filter((word) => !word.right)
    .map((word) => word.text);

test("only misheard words are marked", () => {
  assert.deepEqual(wrong("the cat sat on the mat", "the hat sat on a mat"), ["hat", "a"]);
});

test("punctuation, capital letters and apostrophes don't count", () => {
  assert.deepEqual(wrong("হ'ল, ভাল।", "হল ভাল"), []);
  assert.deepEqual(wrong("The end.", "the end"), []);
});

test("additional and missing words don't shift the others", () => {
  assert.deepEqual(wrong("one two three four", "one two and three four"), ["and"]);
  assert.deepEqual(wrong("one two three four", "one three four"), []);
});

test("vowel signs are part of a word", () => {
  assert.deepEqual(wrong("की", "कि"), ["कि"]);
});
