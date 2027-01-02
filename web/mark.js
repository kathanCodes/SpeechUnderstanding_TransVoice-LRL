// Finds the inaudible mark in synthetic speech: the same test as src/transvoice/watermark.py.
// Nothing is uploaded, the page calculates everything itself.

export const RATE = 16000;
const WINDOW = 320;
const HOP = 160;
const HOPS_PER_CELL = 2;
const CELLS = 256;
const BINS_PER_BAND = 4;
const LOWEST = 8;
const BANDS = 34;

/** Loudness of every band in decibels, one row for every 10 ms. */
function levels(wave) {
  const padded = new Float64Array(Math.ceil(wave.length / HOP) * HOP + WINDOW);
  padded.set(wave, HOP);
  const bins = BANDS * BINS_PER_BAND;
  const cosine = new Float64Array(bins * WINDOW);
  const sine = new Float64Array(bins * WINDOW);
  for (let bin = 0; bin < bins; bin++) {
    for (let n = 0; n < WINDOW; n++) {
      const hann = (0.5 - 0.5 * Math.cos((2 * Math.PI * n) / WINDOW)) / (WINDOW / 2);
      const angle = (2 * Math.PI * ((bin + LOWEST) * n)) / WINDOW;
      cosine[bin * WINDOW + n] = hann * Math.cos(angle);
      sine[bin * WINDOW + n] = hann * Math.sin(angle);
    }
  }
  const rows = padded.length / HOP - 1;
  const result = new Float64Array(rows * BANDS);
  for (let row = 0; row < rows; row++) {
    const frame = padded.subarray(row * HOP, row * HOP + WINDOW);
    for (let band = 0; band < BANDS; band++) {
      let power = 0;
      for (let bin = band * BINS_PER_BAND; bin < (band + 1) * BINS_PER_BAND; bin++) {
        let real = 0;
        let imaginary = 0;
        for (let n = 0, i = bin * WINDOW; n < WINDOW; n++, i++) {
          real += frame[n] * cosine[i];
          imaginary += frame[n] * sine[i];
        }
        power += real * real + imaginary * imaginary;
      }
      result[row * BANDS + band] = 10 * Math.log10(power / BINS_PER_BAND + 1e-12);
    }
  }
  return result;
}

/** The average over `size` neighbours along one direction. At the ends the values are mirrored. */
function average(values, length, step, size) {
  const result = new Float64Array(values.length);
  const half = (size - 1) / 2;
  for (let start = 0; start < values.length; start++) {
    const position = Math.floor(start / step) % length;
    const first = start - position * step;
    let sum = 0;
    for (let offset = -half; offset <= half; offset++) {
      let at = position + offset;
      if (at < 0) at = -at - 1;
      if (at >= length) at = 2 * length - at - 1;
      sum += values[first + at * step];
    }
    result[start] = sum / size;
  }
  return result;
}

function median(values) {
  const sorted = Float64Array.from(values).sort();
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

/** +1 or -1 for every cell, from the hexadecimal digits that Python saved. */
export function signs(digits) {
  const result = new Int8Array(CELLS * BANDS);
  for (let i = 0; i < result.length; i++) {
    const byte = parseInt(digits.substr((i >> 3) * 2, 2), 16);
    result[i] = (byte >> (7 - (i % 8))) & 1 ? 1 : -1;
  }
  return result;
}

/** How clearly the pattern stands out, in standard deviations. Unmarked sound has about 2.5. */
export function evidence(wave, pattern) {
  const loudness = levels(wave);
  const rows = loudness.length / BANDS;
  if (rows < 100) return 0;
  // What neighbours in time, and then in frequency, have in common is speech. Take it off.
  const inTime = average(loudness, rows, BANDS, 4 * HOPS_PER_CELL + 1);
  let rest = loudness.map((value, i) => value - inTime[i]);
  const inFrequency = average(rest, BANDS, 1, 5);
  rest = rest.map((value, i) => value - inFrequency[i]);
  const spread = median(rest.map(Math.abs)) + 1e-9;
  const loudest = loudness.reduce((a, b) => Math.max(a, b), -Infinity);
  rest = rest.map((value, i) =>
    loudness[i] > loudest - 50 ? Math.min(3, Math.max(-3, value / spread)) : 0,
  );

  let best = 0;
  for (let start = 0; start < HOPS_PER_CELL; start++) {
    const cells = Math.floor((rows - start) / HOPS_PER_CELL);
    const folded = new Float64Array(CELLS * BANDS);
    for (let row = 0; row < cells * HOPS_PER_CELL; row++) {
      const cell = Math.floor(row / HOPS_PER_CELL) % CELLS;
      for (let band = 0; band < BANDS; band++) {
        folded[cell * BANDS + band] += rest[(row + start) * BANDS + band];
      }
    }
    const size = Math.sqrt(folded.reduce((sum, value) => sum + value * value, 1e-12));
    for (let shift = 0; shift < CELLS; shift++) {
      let sum = 0;
      for (let i = 0, j = shift * BANDS; i < folded.length; i++, j++) {
        if (j === folded.length) j = 0;
        sum += folded[i] * pattern[j];
      }
      best = Math.max(best, sum / size);
    }
  }
  return best;
}
