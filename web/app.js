import { compare } from "./diff.js";
import { RATE, evidence, signs } from "./mark.js";
import { ENOUGH, PATTERN } from "./pattern.js";
import { Player } from "./player.js";

const LANGUAGES = {
  asm: { name: "Assamese", tag: "as" },
  ory: { name: "Odia", tag: "or" },
  hin: { name: "Hindi", tag: "hi" },
};
const LONGEST = 60; // seconds of a file that are checked

const find = (selector, root = document) => root.querySelector(selector);
const original = find("#original");
const translation = find("#translation");
const players = {
  original: new Player(find(".player", original), "recording"),
  translation: new Player(find(".player", translation), "translation"),
};
let examples = [];
let current;

const voice = () => find("#voice input:checked").value;
const sound = (kind) => `sounds/${current.name}-${kind}.mp3`;

/** A group of radio buttons. */
function choices(group, name, options, chosen, onChange) {
  for (const old of group.querySelectorAll("label")) old.remove();
  for (const [value, text] of options) {
    const label = document.createElement("label");
    const input = Object.assign(document.createElement("input"), { type: "radio", name, value });
    input.checked = value === chosen;
    input.addEventListener("change", () => onChange(value));
    label.append(input, Object.assign(document.createElement("span"), { textContent: text }));
    group.append(label);
  }
}

const directionOf = (example) => `${example.from}-${example.to}`;

function showDirection(direction) {
  const group = examples.filter((example) => directionOf(example) === direction);
  const options = group.map((example) => [example.name, example.english]);
  choices(find("#sentences"), "sentence", options, group[0].name, showExample);
  showExample(group[0].name);
}

function write(target, text, language) {
  target.lang = LANGUAGES[language].tag;
  target.replaceChildren(...[text].flat());
}

function showExample(name) {
  current = examples.find((example) => example.name === name);
  const { from, to } = current;
  find("[data-language]", original).textContent = LANGUAGES[from].name;
  find("[data-language]", translation).textContent = LANGUAGES[to].name;
  write(find("[data-said]"), current.said, from);
  const words = compare(current.said, current.heard).flatMap(({ text, right }) => {
    if (right) return [text, " "];
    return [Object.assign(document.createElement("mark"), { textContent: text }), " "];
  });
  write(find("[data-heard]"), words, from);
  write(find("[data-translation]"), current.translation, to);
  write(find("[data-reference]"), current.reference, to);
  players.original.load(sound("original"), current.bars.original, current.seconds.original);
  showVoice(false);
  find("#verdict").hidden = true;
}

function showVoice(keep) {
  const kind = voice();
  find(".player", translation).classList.toggle("standard", kind === "standard");
  players.translation.load(sound(kind), current.bars[kind], current.seconds[kind], keep);
  find("[data-similarity]").textContent =
    `Similarity to the speaker: ${current.similarity[kind].toFixed(2)} (1 is identical, strangers have about 0.2)`;
}

for (const input of document.querySelectorAll("#voice input")) {
  input.addEventListener("change", () => showVoice(true));
}

/** Any sound file as one channel with 16,000 samples per second. */
async function decode(buffer) {
  const decoded = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(buffer);
  const wave = new Float32Array(Math.min(decoded.length, LONGEST * RATE));
  for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
    const samples = decoded.getChannelData(channel);
    for (let i = 0; i < wave.length; i++) wave[i] += samples[i] / decoded.numberOfChannels;
  }
  return wave;
}

const number = (value) => value.toFixed(1);

async function check(title, read) {
  const verdict = find("#verdict");
  const meter = find(".meter", verdict);
  const say = (headline, text) => {
    find("strong", verdict).textContent = headline;
    find("span", verdict).textContent = text;
    verdict.hidden = false;
  };
  meter.hidden = true;
  say(`${title}:`, "checking …");
  await new Promise((resolve) => setTimeout(resolve, 30)); // let the page show this first
  let found;
  try {
    found = evidence(await decode(await read()), signs(PATTERN));
  } catch {
    say(`${title}:`, "this file can’t be read as sound.");
    return;
  }
  const marked = found > ENOUGH;
  say(
    `${title}: ${marked ? "synthetic" : "no mark found"}.`,
    marked
      ? `The pattern stands out with an evidence of ${number(found)}. The limit is ${number(ENOUGH)}; real speech passes it once in a million times.`
      : `The evidence is ${number(found)} and the limit ${number(ENOUGH)}. So this is real speech, or it was made by other software, or its speed was changed.`,
  );
  meter.hidden = false;
  meter.classList.toggle("marked", marked);
  meter.setAttribute("aria-label", `Evidence ${number(found)}, limit ${number(ENOUGH)}`);
  find("i", meter).style.width = `${Math.min(100, (found / 20) * 100)}%`;
  find("b", meter).style.left = `${(ENOUGH / 20) * 100}%`;
}

const load = async (url) => {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response;
};

for (const button of document.querySelectorAll("[data-check]")) {
  const kind = button.dataset.check;
  button.addEventListener("click", () =>
    check(kind === "original" ? "The recording" : "The translation", async () =>
      (await load(sound(kind === "original" ? "original" : voice()))).arrayBuffer(),
    ),
  );
}

find("#file").addEventListener("change", ({ target }) => {
  const [file] = target.files;
  if (file) check(file.name, () => file.arrayBuffer());
  target.value = "";
});

try {
  examples = await (await load("examples.json")).json();
  const directions = [...new Set(examples.map(directionOf))];
  const name = (direction) =>
    direction
      .split("-")
      .map((code) => LANGUAGES[code].name)
      .join(" → ");
  const options = directions.map((direction) => [direction, name(direction)]);
  choices(find("#directions"), "direction", options, directions[0], showDirection);
  showDirection(directions[0]);
  find("#pair").hidden = false;
} catch (error) {
  console.error(error);
  find("#failed").hidden = false;
}
