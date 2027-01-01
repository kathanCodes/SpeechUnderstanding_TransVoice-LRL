// Which words were misheard? Punctuation, capital letters and the spelling of digits don't count.

const plain = (word) =>
  word
    .normalize("NFC")
    .toLowerCase()
    .replace(/['’‘ʼ\u200b-\u200d]/g, "")
    .replace(/[^\p{L}\p{M}\p{N}]/gu, "");

/** The words of `heard`, each with whether it also is at this place in `said`. */
export function compare(said, heard) {
  const a = said.split(/[\s-]+/).map(plain).filter(Boolean);
  const words = heard.split(/\s+/).filter(Boolean);
  const b = words.map(plain);
  // The longest sequence of words that both texts have in common
  const length = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      length[i][j] =
        a[i] === b[j] ? length[i + 1][j + 1] + 1 : Math.max(length[i + 1][j], length[i][j + 1]);
    }
  }
  const result = words.map((text) => ({ text, right: false }));
  for (let i = 0, j = 0; i < a.length && j < b.length; ) {
    if (a[i] === b[j]) {
      result[j].right = true;
      i++;
      j++;
    } else if (length[i + 1][j] >= length[i][j + 1]) i++;
    else j++;
  }
  return result;
}
