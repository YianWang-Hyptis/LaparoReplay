"use strict";
const $ = (id) => document.getElementById(id),
  canvas = $("surface");
const token = location.hash.slice(1),
  gl = canvas.getContext("webgl2", { alpha: false, antialias: false, preserveDrawingBuffer: true });
function fail(text) {
  $("notice").textContent = text;
}
if (!gl) {
  fail("Enable WebGL 2 to use the viewer.");
  throw Error("no WebGL2");
}
const program = gl.createProgram();
function add(type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(sh));
  gl.attachShader(program, sh);
}
add(
  gl.VERTEX_SHADER,
  `#version 300 es
precision highp float;
layout(location=0) in vec3 p;
layout(location=1) in vec3 a;
layout(location=2) in vec3 b;
layout(location=3) in vec4 color;
uniform mat3 R;
uniform vec3 offset;
uniform float focal;
uniform float mag;
uniform bool points;
out vec4 rgba;
out vec2 ellipse;
void main(){
  vec3 v=R*p+offset;
  rgba=color;
  vec2 corner=vec2((gl_VertexID&1)==1?1.:-1.,(gl_VertexID&2)==2?1.:-1.);
  ellipse=corner;
  vec2 screen;
  if(v.z<=0.03){gl_Position=vec4(3.,3.,3.,1.);gl_PointSize=1.;return;}
  float f=focal*mag/v.z;
  gl_Position=vec4(f*v.x/320.,-f*v.y/256.,0.,1.);
  if(points){
    screen=corner*1.1;rgba.a=1.;
  }else{
    mat3 C=mat3(a.x,a.y,a.z,a.y,b.x,b.y,a.z,b.y,b.z);
    vec3 x=vec3(1.,0.,-clamp(v.x/v.z,-.8,.8))*R*f;
    vec3 y=vec3(0.,1.,-clamp(v.y/v.z,-.7,.7))*R*f;
    float u=dot(x,C*x)+.3,w=dot(y,C*y)+.3,h=dot(x,C*y);
    float l=sqrt(max(u,.3));
    float m=h/l;
    ellipse=corner*3.34;
    screen=vec2(l*ellipse.x,m*ellipse.x+sqrt(max(.3,w-m*m))*ellipse.y);
  }
  gl_Position.xy+=screen/vec2(320.,-256.);
}`,
);
add(
  gl.FRAGMENT_SHADER,
  `#version 300 es
precision highp float;
in vec4 rgba;
in vec2 ellipse;
uniform bool points;
out vec4 pixel;
void main(){
  float v=dot(ellipse,ellipse);
  if(points){if(v>1.)discard;pixel=rgba;return;}
  float alpha=min(.99,rgba.a*exp(-.5*max(0.,v)));
  if(alpha<.00392)discard;
  pixel=vec4(rgba.rgb,alpha);
}`,
);
gl.linkProgram(program);
if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
gl.useProgram(program);
gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());

for (let i = 0; i < 4; i++) {
  gl.enableVertexAttribArray(i);
  gl.vertexAttribDivisor(i, 1);
  gl.vertexAttribPointer(
    i,
    i === 3 ? 4 : 3,
    i === 3 ? gl.UNSIGNED_BYTE : gl.FLOAT,
    i === 3,
    40,
    i * 12,
  );
}
gl.enable(gl.BLEND);
gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
gl.clearColor(0.017, 0.033, 0.049, 1);
const U = (name) => gl.getUniformLocation(program, name);
let cloud,
  depth,
  sorted,
  order,
  bins,
  keys,
  focus = 50,
  pan = [0, 0],
  mag = 1,
  yaw = 0,
  pitch = 0;
let pointMode = false,
  seed = false,
  drawPending = false,
  sortPending = false;
function request(sort = false) {
  sortPending = sortPending || sort;
  if (!drawPending) {
    drawPending = true;
    requestAnimationFrame(draw);
  }
}
function draw() {
  drawPending = false;
  if (!cloud) return;
  const c = Math.cos(yaw),
    s = Math.sin(yaw),
    u = Math.cos(pitch),
    v = Math.sin(pitch);
  const R = [c, s * v, -s * u, 0, u, v, s, -c * v, c * u];
  const n = depth.length;
  // Sort back to front only when the view direction or field changes.
  if (sortPending) {
    sortPending = false;
    bins.fill(0);
    let lo = Infinity,
      hi = -Infinity;
    for (let i = 0, j = 0; i < n; i++, j += 10) {
      const z = R[2] * cloud[j] + R[5] * cloud[j + 1] + R[8] * cloud[j + 2];
      lo = Math.min(lo, z);
      hi = Math.max(hi, z);
      depth[i] = z;
    }
    const norm = 65535 / Math.max(1e-6, hi - lo);
    for (let i = 0; i < n; i++) {
      let k = Math.max(0, Math.min(65535, ((hi - depth[i]) * norm) | 0));
      keys[i] = k;
      bins[k]++;
    }
    for (let k = 0, t = 0; k < 65536; k++) {
      let a = bins[k];
      bins[k] = t;
      t += a;
    }
    for (let i = 0; i < n; i++) order[bins[keys[i]]++] = i;
    const src = new Uint32Array(cloud.buffer);
    for (let i = 0; i < n; i++) {
      const off = order[i] * 10;
      for (let k = 0; k < 10; k++) sorted[i * 10 + k] = src[off + k];
    }
    gl.bufferData(gl.ARRAY_BUFFER, sorted, gl.DYNAMIC_DRAW);
  }
  gl.uniformMatrix3fv(U("R"), false, R);
  gl.uniform3f(U("offset"), (pan[0] - R[6]) * focus, (pan[1] - R[7]) * focus, (1 - R[8]) * focus);
  gl.uniform1f(U("mag"), mag);
  gl.uniform1i(U("points"), seed || pointMode);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);
  $("points").classList.toggle("active", seed || pointMode);
  $("field").classList.toggle("active", !seed && !pointMode);
  $("field").disabled = seed;
}
function show(bytes, isSeed) {
  if (!bytes.byteLength || bytes.byteLength % 40) throw Error("Invalid snapshot");
  seed = isSeed;
  cloud = new Float32Array(bytes);
  let n = cloud.length / 10;
  const z = [];
  for (let i = 2; i < cloud.length; i += 310) if (cloud[i] > 0.03) z.push(cloud[i]);
  z.sort((a, b) => a - b);
  focus = z[z.length >> 1] || 50;
  depth = new Float32Array(n);
  order = new Uint32Array(n);
  keys = new Uint16Array(n);
  bins = new Uint32Array(65536);
  sorted = new Uint32Array(n * 10);
  $("count").textContent = n.toLocaleString("en-US");
  request(true);
}
$("field").onclick = () => {
  pointMode = false;
  request();
};
$("points").onclick = () => {
  pointMode = true;
  request();
};
$("reset").onclick = canvas.ondblclick = () => {
  pan = [0, 0];
  mag = 1;
  pitch = yaw = 0;
  request(true);
};
$("expand").onclick = () =>
  document.fullscreenElement ? document.exitFullscreen() : $("stage").requestFullscreen();
canvas.onpointerdown = (e) => canvas.setPointerCapture(e.pointerId);
canvas.onpointermove = (e) => {
  if (!canvas.hasPointerCapture(e.pointerId)) return;
  if (e.shiftKey || e.buttons === 2) {
    pan[0] += e.movementX / (canvas.clientWidth * mag);
    pan[1] += e.movementY / (canvas.clientWidth * mag);
  } else {
    yaw += e.movementX * 0.005;
    pitch = Math.max(-1.5, Math.min(1.5, pitch - e.movementY * 0.005));
  }
  request(true);
};
canvas.oncontextmenu = (e) => e.preventDefault();
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    mag = Math.max(0.18, Math.min(9, mag * Math.exp(-e.deltaY * 0.0015)));
    request();
  },
  { passive: false },
);
let state,
  selected = -1,
  follow = true,
  playing = false,
  pausedAt = 0,
  applied = "",
  intent = "",
  pending = false,
  frame = 0,
  wait,
  epoch = 0;
const label = {
  seed: "Initial points",
  live: "Training",
  checkpoint: "Checkpoint",
  snapshot: "Snapshot",
};
const fmt = (x) => x.toLocaleString("en-US");
const range = $("iteration"),
  video = $("frame");
async function get(path) {
  const r = await fetch(path, { headers: { Authorization: "Bearer " + token }, cache: "no-store" });
  if (r.status === 403) throw Error("Open the full preview URL printed in the terminal.");
  if (!r.ok) throw Error("Snapshot not ready");
  return r;
}
function selection() {
  if (!state?.data.length) return;
  const d = state.data;
  let i = follow ? d.length - 1 : d.findIndex((a) => a.step === selected);
  if (i < 0) i = 0;
  const s = d[i];
  selected = s.step;
  range.max = d.length - 1;
  range.value = i;
  range.disabled = d.length <= 1;
  $("step").textContent = fmt(s.step);
  $("follow").classList.toggle("active", follow);
  video.max = state.n - 1;
  video.disabled = s.fixed !== null || s.kind === "seed";
  const k = s.fixed ?? (s.kind === "seed" ? 0 : frame);
  video.value = k;
  $("time").textContent = (k / 30).toFixed(2) + " s";
  $("hint").textContent = video.disabled
    ? "Reference frame " + k
    : "Frame " + k + " / " + (state.n - 1) + "  ·  30 fps";
  const key = s.step + "/" + k;
  if (intent === key || (applied === key && intent === "")) return;
  clearTimeout(wait);
  const id = ++epoch;
  intent = key;
  wait = setTimeout(async () => {
    if (pending) {
      intent = "";
      selection();
      return;
    }
    pending = true;
    try {
      fail("Loading snapshot…");
      const bytes = await (await get("/view/" + key)).arrayBuffer();
      if (id !== epoch) return;
      show(bytes, s.kind === "seed");
      $("label").textContent =
        label[s.kind] + "  ·  " + fmt(s.step) + "  ·  " + (k / 30).toFixed(2) + " s";
      applied = key;
      fail("");
    } catch (e) {
      if (id === epoch) fail(e.message);
    } finally {
      pending = false;
      if (id === epoch) intent = "";
    }
  }, 110);
}
function manual() {
  follow = false;
  playing = false;
  $("play").textContent = "Play";
}
range.oninput = () => {
  manual();
  selected = state.data[+range.value].step;
  selection();
};
video.oninput = () => {
  frame = +video.value;
  selection();
};
$("start").onclick = () => {
  manual();
  selected = 0;
  selection();
};
$("follow").onclick = () => {
  manual();
  follow = true;
  selection();
};
$("play").onclick = () => {
  if (playing) {
    manual();
    return;
  }
  if (!state?.data.length) return;
  follow = false;
  playing = true;
  $("play").textContent = "Pause";
  if (+range.value === state.data.length - 1) selected = state.data[0].step;
  pausedAt = Date.now();
  selection();
};
setInterval(() => {
  if (!playing || pending || intent || Date.now() - pausedAt < 1100) return;
  if (+range.value === state.data.length - 1) {
    manual();
    return;
  }
  selected = state.data[+range.value + 1].step;
  pausedAt = Date.now();
  selection();
}, 180);
async function poll() {
  try {
    state = await (await get("/state")).json();
    const d = state.data,
      w = state.windows;
    if (selected === -1) frame = state.reference;
    $("badge").textContent =
      state.status === "COMPLETE"
        ? "Complete"
        : state.status === "FAILED"
          ? "Stopped"
          : state.live
            ? "●  Training"
            : "Saved steps";
    $("phase").textContent = state.phase;
    $("progress").textContent = fmt(state.progress) + " / " + fmt(state.total);
    $("meter").max = state.total;
    $("meter").value = state.progress;
    $("loss").textContent = state.loss === null ? "" : "Loss " + state.loss.toFixed(5);
    $("status").textContent = state.error || d.length + " snapshots  ·  " + state.n + " frames";
    $("spark").style.display = w.length ? "block" : "none";
    if (w.length) {
      const high = Math.max(...w.map((x) => x[1]));
      const line = w
        .map(
          ([x, y], i) =>
            (i ? "L" : "M") +
            ((i * 278) / Math.max(1, w.length - 1) + 1) +
            " " +
            (47 - (43 * y) / high),
        )
        .join(" ");
      $("fill").setAttribute("d", line + " L" + (w.length === 1 ? 1 : 279) + " 50 L1 50 Z");
      $("line").setAttribute("d", line);
      $("windows").textContent =
        w.length + " windows  ·  last: " + fmt(w[w.length - 1][1]) + " points";
    }
    gl.uniform1f(U("focal"), state.focal);
    selection();
  } catch (e) {
    $("badge").textContent = "Disconnected";
    fail(
      e.message.includes("full preview URL")
        ? e.message
        : "Viewer offline. You can still rotate the current snapshot.",
    );
  }
  setTimeout(poll, 2000);
}
poll();
