// A play button and a waveform that shows the position. Only one player makes sound at a time.

const PLAY = "M7 4.5v15l12.5-7.500z";
const PAUSE = "M6.500 4.500h4v15h-4zM13.500 4.500h4v15h-4z";
const players = new Set();

const clock = (seconds) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

export class Player {
  constructor(root, name) {
    this.root = root;
    this.audio = new Audio();
    this.audio.preload = "none";
    this.bars = [];
    root.innerHTML = `
      <button type="button"><svg viewBox="0 0 24 24" aria-hidden="true"><path /></svg></button>
      <div class="wave">
        <svg viewBox="0 0 120 100" preserveAspectRatio="none" aria-hidden="true">
          <path class="all" /><path class="done" />
        </svg>
        <input type="range" min="0" step="0.1" value="0" />
      </div>
      <output></output>`;
    this.button = root.querySelector("button");
    this.icon = root.querySelector("button path");
    this.slider = root.querySelector("input");
    this.time = root.querySelector("output");
    this.slider.setAttribute("aria-label", `Position in the ${name}`);
    this.name = name;
    this.button.addEventListener("click", () => this.toggle());
    this.slider.addEventListener("input", () => {
      this.position = Number(this.slider.value);
      this.audio.currentTime = this.position;
      this.draw();
    });
    for (const event of ["play", "pause", "ended"]) this.audio.addEventListener(event, () => this.draw());
    players.add(this);
    this.draw();
  }

  /** Another sound. With `keep` it goes on at the same place, to compare two voices. */
  load(source, bars, seconds, keep = false) {
    const playing = keep && !this.audio.paused;
    this.position = keep ? Math.min(this.position, seconds) : 0;
    this.audio.pause();
    this.audio.src = source;
    this.audio.currentTime = this.position;
    this.seconds = seconds;
    this.slider.max = seconds;
    this.bars = bars.map((height, i) => {
      const size = Math.max(height, 3);
      return `M${i + 0.18} ${50 - size / 2}h.64v${size}h-.64z`;
    });
    this.root.querySelector(".all").setAttribute("d", this.bars.join(""));
    this.draw();
    if (playing) this.toggle();
  }

  async toggle() {
    if (!this.audio.paused) {
      this.audio.pause();
      return;
    }
    for (const other of players) if (other !== this) other.audio.pause();
    try {
      await this.audio.play();
      this.follow();
    } catch (error) {
      if (error.name !== "AbortError") throw error; // another sound was chosen in the meantime
    }
  }

  follow() {
    this.position = this.audio.ended ? 0 : this.audio.currentTime;
    this.draw();
    if (!this.audio.paused) requestAnimationFrame(() => this.follow());
  }

  draw() {
    const playing = !this.audio.paused;
    const position = this.position ?? 0;
    this.icon.setAttribute("d", playing ? PAUSE : PLAY);
    this.button.setAttribute("aria-label", `${playing ? "Pause" : "Play"} the ${this.name}`);
    const done = this.bars.slice(0, Math.round((position / (this.seconds || 1)) * this.bars.length));
    this.root.querySelector(".done").setAttribute("d", done.join(""));
    this.slider.value = position;
    this.slider.setAttribute("aria-valuetext", `${Math.round(position)} seconds`);
    this.time.textContent = clock(playing || position ? position : (this.seconds ?? 0));
  }
}
