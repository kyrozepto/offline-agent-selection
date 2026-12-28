// Source: reference/boxing/per_model_test.csv, env = peregrines (e_offline, e_online).
// Each row is [model, offline score, online score, validation pick].
const models = [
  ["Qwen3 8B", 3.502, 1.776, ""],
  ["Llama 3.1 8B", 3.64, 3.485, ""],
  ["Qwen3 14B", 2.54, 3.85, ""],
  ["Qwen3 32B", 2.647, 1.526, "off"],
  ["Gemma 3 12B", 3.261, 1.512, ""],
  ["Phi-4 14B", 2.72, 1.151, "on"],
  ["Qwen3 4B", 3.807, 3.389, ""],
  ["Gemma 3 4B", 4.575, 4.371, ""],
  ["Llama 3.2 3B", 4.562, 4.859, ""],
  ["OLMo 3 7B DPO", 4.252, 3.978, ""],
];
const notes = [
  "Scored on supplied experiments, Qwen3 14B ranks first.",
  "On their own experiments, Phi-4 leads and Qwen3 14B drops to seventh.",
];
const list = document.getElementById("ranks");
const buttons = document.querySelectorAll(".switch button");
const max = Math.max(...models.flatMap((m) => [m[1], m[2]]));

const rows = models.map((m) => {
  const li = document.createElement("li");
  li.className = m[3];
  const tag = { off: "Offline pick", on: "Online pick" }[m[3]];
  li.innerHTML = `<span class="n"></span><span>${m[0]}${tag ? ` <b>${tag}</b>` : ""}</span>` +
    `<div><div class="bar"></div></div><span class="v"></span>`;
  return { m, li };
});

function show(mode) {
  const step = matchMedia("(max-width: 600px)").matches ? 48 : 38;
  rows.sort((a, b) => a.m[mode + 1] - b.m[mode + 1]);
  rows.forEach(({ m, li }, i) => {
    li.style.transform = `translateY(${i * step}px)`;
    li.querySelector(".n").textContent = i + 1;
    li.querySelector(".v").textContent = m[mode + 1].toFixed(2);
    li.querySelector(".bar").style.width = `${(100 * m[mode + 1]) / max}%`;
    li.setAttribute("aria-posinset", i + 1);
    li.setAttribute("aria-setsize", rows.length);
  });
  document.getElementById("mode-note").textContent = notes[mode];
  buttons.forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.mode === mode)));
  current = mode;
}

let current = 0;
rows.forEach(({ li }) => list.append(li));
buttons.forEach((b) => b.addEventListener("click", () => show(+b.dataset.mode)));
addEventListener("resize", () => show(current));
show(0);

// Copy button for the BibTeX entry. It stays hidden where the clipboard is unavailable.
const copy = document.getElementById("copy");
if (navigator.clipboard) {
  copy.hidden = false;
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(document.getElementById("bib").textContent);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Copy failed";
    }
    setTimeout(() => { copy.textContent = "Copy"; }, 1500);
  });
}
