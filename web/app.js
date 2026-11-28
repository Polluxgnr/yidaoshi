import { FilesetResolver, HandLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { featurize } from "./features.js";
import { Model } from "./model.js";
import { Stabilizer } from "./stabilizer.js";

const HANZI = ["", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"];
const PINYIN = ["", "yī", "èr", "sān", "sì", "wǔ", "liù", "qī", "bā", "jiǔ", "shí"];
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10],
  [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18],
  [18, 19], [19, 20]];

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const stab = new Stabilizer();
let landmarker, model, running = false, lastVideoTime = -1;
let target = 1, counted = 0;

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function buildGuide(icons) {
  const grid = $("guide");
  grid.innerHTML = "";
  for (let k = 1; k <= 10; k++) {
    const pts = icons[String(k)];
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const pad = 0.25, minX = Math.min(...xs) - pad, maxX = Math.max(...xs) + pad;
    const minY = Math.min(...ys) - pad, maxY = Math.max(...ys) + pad;
    const path = BONES.map(([a, b]) =>
      `M${pts[a][0].toFixed(3)},${(-pts[a][1]).toFixed(3)}L${pts[b][0].toFixed(3)},${(-pts[b][1]).toFixed(3)}`).join("");
    const cell = document.createElement("div");
    cell.className = "guide-cell";
    cell.id = `guide-${k}`;
    cell.innerHTML = `<svg viewBox="${minX} ${-maxY} ${maxX - minX} ${maxY - minY}" aria-hidden="true">
        <path d="${path}" /></svg>
      <span class="guide-num">${k}</span><span class="guide-hanzi">${HANZI[k]}</span>`;
    grid.appendChild(cell);
  }
}

function drawHand(lm, color) {
  ctx.lineWidth = Math.max(2, canvas.width / 320);
  ctx.strokeStyle = color;
  ctx.lineCap = "round";
  ctx.beginPath();
  for (const [a, b] of BONES) {
    ctx.moveTo(lm[a][0], lm[a][1]);
    ctx.lineTo(lm[b][0], lm[b][1]);
  }
  ctx.stroke();
  ctx.fillStyle = "#ffffff";
  for (const [x, y] of lm) { ctx.beginPath(); ctx.arc(x, y, ctx.lineWidth * 1.2, 0, 7); ctx.fill(); }
}

function render(state, probs) {
  const n = state.committed;
  $("number").textContent = n ? String(n) : "–";
  $("hanzi").textContent = n ? HANZI[n] : "";
  $("pinyin").textContent = n ? PINYIN[n] : (probs ? "no number" : "show me a hand");
  const conf = state.smoothed ? Math.max(...state.smoothed.slice(1)) : 0;
  $("conf-bar").style.width = `${Math.round(100 * (state.leader ? conf : 0))}%`;
  $("hold-bar").style.width = `${Math.round(100 * (state.progress || 0))}%`;
  for (let k = 1; k <= 10; k++) {
    const cell = $(`guide-${k}`);
    cell.classList.toggle("active", k === n);
    cell.classList.toggle("target", k === target && counted < 10);
    cell.classList.toggle("done", k < target || counted === 10);
  }
  if (n === target && counted < 10) {
    counted = target;
    target = Math.min(10, target + 1);
    if (counted === 10) $("challenge").textContent = "Counted to ten. 十 ✓";
  }
  if (counted < 10) $("challenge").textContent = `Count to ten: show ${target} (${HANZI[target]})`;
  $("counted").textContent = `${counted} / 10`;
}

function loop() {
  if (!running) return;
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const now = performance.now();
    const res = landmarker.detectForVideo(video, now);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    let probs = null;
    if (res.landmarks && res.landmarks.length) {
      const W = video.videoWidth, H = video.videoHeight;
      const lm = res.landmarks[0].map((p) => [p.x * W, p.y * H]); // pixels: isotropic, like training
      probs = model.probabilities(featurize(lm));
      drawHand(lm, cssVar("--accent"));
    }
    render(stab.update(probs, now), probs);
  }
  requestAnimationFrame(loop);
}

async function start() {
  $("start").disabled = true;
  $("start").textContent = "Loading…";
  try {
    const [vision, m] = await Promise.all([
      FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"),
      Model.load("./model.json"),
    ]);
    model = m;
    const options = (delegate) => ({
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate,
      },
      runningMode: "VIDEO",
      numHands: 1,
    });
    try {
      landmarker = await HandLandmarker.createFromOptions(vision, options("GPU"));
    } catch {
      landmarker = await HandLandmarker.createFromOptions(vision, options("CPU")); // no WebGL
    }
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 540 }, audio: false });
    video.srcObject = stream;
    await video.play();
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    $("start").hidden = true;
    $("stage").classList.add("live");
    running = true;
    loop();
  } catch (err) {
    $("start").disabled = false;
    $("start").textContent = "Start camera";
    $("error").textContent = `Could not start: ${err.message || err}`;
  }
}

$("start").addEventListener("click", start);
$("reset").addEventListener("click", () => { target = 1; counted = 0; render(stab.update(null, 0), null); });
fetch("./model.json").then((r) => r.json()).then((spec) => buildGuide(spec.icons));
