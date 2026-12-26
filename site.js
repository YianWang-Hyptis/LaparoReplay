'use strict';
document.documentElement.classList.add('js');
const $ = (selector, parent = document) => parent.querySelector(selector);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');

// Small screens need subtitles large enough to read without zooming the video.
const captions = [
  [0.07, 2.39, "This study uses surgical recordings"],
  [2.39, 5.214, "to reconstruct hidden anatomy in 3D."],
  [5.815, 8.09, "Surgeons use laparoscopy to treat"],
  [8.09, 11.416, "symptomatic gallstones and selected liver tumours."],
  [11.838, 14.11, "After surgery, they review the footage"],
  [14.11, 16.461, "to assess technique and guide trainees."],
  [16.925, 19.41, "The recording shows how the forceps move."],
  [19.72, 21.48, "But as they cross this vessel,"],
  [21.48, 23.618, "they hide how the tissue responds."],
  [24.085, 25.53, "With existing methods,"],
  [25.53, 26.71, "colours look flat,"],
  [26.71, 28.64, "fine texture disappears,"],
  [28.64, 30.659, "and the vessel is hard to trace."],
  [31.25, 32.656, "With LaparoReplay,"],
  [32.656, 35.168, "the same frames show more tissue detail."],
  [35.33, 36.975, "The replay shows the vessel"],
  [36.975, 38.793, "before the forceps move away."],
  [39.29, 41.52, "As the camera and instruments move,"],
  [41.52, 44.144, "different parts of the tissue come into view."],
  [44.49, 47.325, "LaparoReplay brings these views together"],
  [47.325, 50.072, "in one continuous 3D Gaussian field."],
  [50.72, 52.62, "Some points move with the tissue."],
  [52.62, 54.529, "Others remain almost still."],
  [54.64, 56.3, "Where the evidence is limited,"],
  [56.3, 58.358, "motion remains uncertain."],
  [58.815, 61.46, "Earlier views help reconstruct the tissue"],
  [61.46, 62.87, "when an instrument hides it."],
  [63.465, 65.335, "Surgeons can review the action"],
  [65.335, 67.761, "and the tissue beneath it side by side."],
  [68.285, 70.225, "The replay preserves tissue contours"],
  [70.225, 73.324, "under both artificial and natural occlusion."],
  [73.71, 76.095, "The original frame is set aside."],
  [76.095, 78.36, "An instrument is added digitally."],
  [78.36, 80.445, "The replay shows a similar curve"],
  [80.445, 82.476, "at the same time and viewpoint."],
  [83.1, 85.805, "Here, the instrument blocks the only view."],
  [85.805, 88.325, "Frames from before and after the occlusion"],
  [88.325, 90.45, "were withheld from reconstruction."],
  [90.745, 93.577, "The replay shows the same curved edge."],
  [94.315, 96.391, "LaparoStream is a dataset"],
  [96.391, 98.63, "for developing and evaluating methods"],
  [98.63, 100.14, "for anatomical replay."],
  [100.455, 103.5, "It covers 50 procedures in 50 patients,"],
  [103.5, 106.615, "with 82 continuous two-minute sequences"],
  [106.615, 110.247, "totalling over 295,000 frames."],
  [110.725, 112.81, "The recordings span six activities"],
  [112.81, 115.931, "in laparoscopic liver and gallbladder surgery."],
  [116.54, 118.69, "For each frame, a depth map shows"],
  [118.69, 120.833, "which surfaces are closer to the camera."],
  [121.28, 123.22, "The pose shows where the camera was"],
  [123.22, 124.732, "and which way it pointed."],
  [125.14, 127.715, "Two experts checked each instrument’s outline"],
  [127.715, 128.855, "in every frame."],
  [129.11, 131.162, "Each instrument keeps its own label."],
  [131.63, 134.152, "Together, these data support five tasks."],
  [134.48, 136.808, "One mask separates tools from tissue."],
  [137.26, 139.596, "Individual masks tell the tools apart."],
  [140.06, 142.411, "The labels track each tool as it moves."],
  [142.82, 145.385, "Here, the activity is gallbladder removal."],
  [145.89, 148.7, "Finally, the changing views help reconstruct"],
  [148.7, 150.551, "the tissue behind the instruments."],
  [151.37, 154.163, "Together, LaparoReplay and LaparoStream"],
  [154.163, 157.213, "expand what we can learn from surgical videos —"],
  [157.213, 160.3, "both in clinical practice and in research."]
];

// A case has a single 1280 × 512 stream. The left half is the recording and
// the right half is the replay with the identical frame index. Only the crop moves.
function compare(box, movie) {
  const canvas = $('canvas', box);
  const ctx = canvas.getContext('2d', { alpha: false });
  const grip = $('.divider', box);
  const original = $('.original', box);
  const replay = $('.replay', box);
  const poster = new Image();
  const w = canvas.width, h = canvas.height;
  let percent = 50, dragging = null, startTouch = null, hasFrame = false;
  function draw() {
    // Preserve the last displayed frame during seeks or buffering.
    if (movie.readyState >= 2) hasFrame = true;
    else if (hasFrame) return;
    const src = hasFrame ? movie : poster;
    if (src === poster && !poster.naturalWidth) return;
    const x = Math.round(percent * w / 100);
    if (x > 0) ctx.drawImage(src,0,0,x,h,0,0,x,h);
    if (x < w) ctx.drawImage(src,w+x,0,w-x,h,x,0,w-x,h);
  }
  let raf = null;
  const useFrames = typeof movie.requestVideoFrameCallback === 'function';
  function refresh() {
    raf = null;
    draw();
    if (!movie.paused && !movie.ended) queue();
  }
  function queue() {
    if (raf !== null) return;
    raf = useFrames ? movie.requestVideoFrameCallback(refresh) : requestAnimationFrame(refresh);
  }
  movie.addEventListener('playing', queue);
  for (const ev of ['loadeddata','pause','seeked']) movie.addEventListener(ev,draw);
  poster.onload = draw;
  poster.src = movie.poster;
  function set(value) {
    percent = Math.max(0, Math.min(100, Math.round(value*10)/10));
    grip.style.setProperty('--split', percent+'%');
    grip.setAttribute('aria-valuenow',percent);
    grip.setAttribute('aria-valuetext',Math.round(percent)+'% original video, '+(100-Math.round(percent))+'% recreated view');
    const size = grip.getBoundingClientRect().width;
    original.style.opacity = size*percent/100 > original.offsetWidth + 19 ? 1 : 0;
    replay.style.opacity = size*(100-percent)/100 > replay.offsetWidth + 19 ? 1 : 0;
    draw();
  }
  function move(e) {
    if (dragging !== e.pointerId) return;
    if (startTouch) {
      const dx = Math.abs(e.clientX - startTouch.x);
      const dy = Math.abs(e.clientY - startTouch.y);
      if (dy > 5 && dy > dx) return;
      if (dx < 5 && e.type !== 'pointerup') return;
      startTouch = null;
    }
    const rect = grip.getBoundingClientRect();
    const x = e.clientX - rect.left;
    set(x <= 5 ? 0 : x >= rect.width - 5 ? 100 : x*100/rect.width);
  }
  grip.addEventListener('pointerdown', e => {
    if (e.button !== 0 || !e.isPrimary) return;
    dragging = e.pointerId;
    // A vertical swipe across a case should only scroll the page.
    startTouch = e.pointerType === 'touch' ? {x:e.clientX, y:e.clientY} : null;
    grip.setPointerCapture(dragging);
    grip.classList.add('moving');
    move(e);
  });
  grip.addEventListener('pointermove',move);
  grip.addEventListener('pointerup',move);
  grip.addEventListener('lostpointercapture', () => {
    dragging = null;
    startTouch = null;
    grip.classList.remove('moving');
  });
  grip.addEventListener('keydown',e => {
    const inc = e.shiftKey ? 10 : 2;
    const values = {Home:0, End:100, ArrowLeft:percent-inc, ArrowRight:percent+inc,
      ArrowUp:percent+inc, ArrowDown:percent-inc, PageUp:percent+10, PageDown:percent-10};
    if (Object.hasOwn(values,e.key)) {
      e.preventDefault();
      set(values[e.key]);
    }
  });
  if ('ResizeObserver' in window) new ResizeObserver(()=>set(percent)).observe(grip);
  set(Number(box.dataset.split || 50));
}

function formatTime(t) {
  const sec = Math.floor(t||0);
  return Math.floor(sec/60)+':'+String(sec%60).padStart(2,'0');
}

const players = [];
let theater = null;
function refreshPlayers() { for (const player of players) player.sync(); }
function prepare(box) {
  const movie = $('video', box);
  const play = $('.toggle', box), audio = $('.audio', box);
  const expand = $('.expand', box), progress = $('.progress', box);
  const position = $('.position', box), duration = $('.duration', box);
  const caption = $('.caption',box);
  const label = box.dataset.label;
  let visible = false, stopped = false, manual = false, scrubbing = false, timer = 0;
  movie.controls = false;
  movie.muted = true;
  if (!audio) compare(box,movie);
  function sync() {
    const enlarged = document.fullscreenElement || theater;
    const focused = enlarged ? enlarged === box : visible;
    if (document.hidden || !focused || stopped || (reduceMotion.matches && !manual)) {
      movie.pause();
    } else if (movie.paused) {
      movie.play().catch(state);
    }
  }
  function toggle() {
    if (movie.paused) {
      stopped = false;
      manual = true;
      movie.play().catch(state);
    } else {
      stopped = true;
      movie.pause();
    }
  }
  function update() {
    const total = Number.isFinite(movie.duration) ? movie.duration : +progress.max;
    const t = scrubbing ? +progress.value : movie.currentTime;
    if (!scrubbing) progress.value = t;
    progress.style.setProperty('--done',100*t/total+'%');
    progress.setAttribute('aria-valuetext', formatTime(t)+' of '+formatTime(Math.round(total)));
    position.textContent = formatTime(t);
    if (caption) {
      const line = t === 0 && movie.paused ? captions[0][2]
        : captions.find(([start,end]) => t>=start && t<end)?.[2] || '';
      if (line !== caption.textContent) caption.textContent = line;
    }
  }
  function state() {
    box.classList.toggle('playing',!movie.paused);
    play.setAttribute('aria-label',(movie.paused ? 'Play ' : 'Pause ')+label);
    clearInterval(timer);
    if (!movie.paused) timer = setInterval(update,85);
    update();
  }
  progress.setAttribute('aria-label',label+' video time');
  progress.addEventListener('pointerdown',()=>{scrubbing=true;});
  progress.addEventListener('lostpointercapture',()=>{scrubbing=false;});
  progress.addEventListener('pointercancel',()=>{scrubbing=false;});
  function seek() {
    const t = Math.min(+progress.value,+progress.max-.035);
    if (!movie.readyState && movie.preload === 'none') {
      movie.preload = 'auto';
      movie.load();
    }
    movie.currentTime = t;
    update();
  }
  progress.addEventListener('input', seek);
  progress.addEventListener('change',()=>{scrubbing=false;seek();});
  movie.addEventListener('loadedmetadata', () => {
    progress.max = movie.duration;
    duration.textContent = formatTime(Math.round(movie.duration));
    update();
  });
  for (const ev of ['play','playing','pause','ended']) movie.addEventListener(ev,state);
  for (const ev of ['timeupdate','seeked']) movie.addEventListener(ev,update);
  play.addEventListener('click',toggle);
  if (audio) {
    movie.addEventListener('click',toggle);
    audio.addEventListener('click',()=>{
      movie.muted = !movie.muted;
      if (!movie.muted && movie.paused) toggle();
    });
    movie.addEventListener('volumechange',()=>{
      box.classList.toggle('audible',!movie.muted);
      audio.setAttribute('aria-label',movie.muted ? 'Unmute narration' : 'Mute narration');
    });
  }
  function resized() {
    const large = document.fullscreenElement === box || theater === box;
    box.classList.toggle('large',large);
    expand.setAttribute('aria-label',(large ? 'Exit full screen' : 'Enter full screen')+' for '+label);
    sync();
  }
  expand.addEventListener('click',async()=>{
    if (theater) { exitTheater(); return; }
    if (document.fullscreenElement) { await document.exitFullscreen(); return; }
    try {
      if (box.requestFullscreen && document.fullscreenEnabled) {
        await box.requestFullscreen();
        return;
      }
    } catch { /* Use the full viewport on browsers without element fullscreen. */ }
    theater = box;
    box.classList.add('theater');
    document.body.classList.add('expanded');
    resized();
    refreshPlayers();
  });
  document.addEventListener('fullscreenchange',resized);
  reduceMotion.addEventListener('change',()=>{manual=false;sync();});
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(entries=>{
      const entry = entries[entries.length-1];
      visible = entry.isIntersecting && entry.intersectionRatio >= .22;
      sync();
    }, {threshold:[0,.22]}).observe(box);
  } else { visible=true; sync(); }
  state();
  players.push({box,sync,resized});
}
function exitTheater() {
  if (!theater) return;
  const box = theater;
  theater = null;
  document.body.classList.remove('expanded');
  box.classList.remove('theater');
  for (const player of players) player.resized();
  $('.expand',box).focus({preventScroll:true});
}
document.addEventListener('keydown',e=>{if(e.key==='Escape')exitTheater();});
document.addEventListener('visibilitychange',refreshPlayers);
document.querySelectorAll('.player').forEach(prepare);

// Keep the two viewpoints in a single continuous loop. Honour explicit motion preferences.
const field = $('#field');
const portrait = matchMedia('(max-width: 690px)');
function fieldPath() {
  return portrait.matches ? 'assets/field-mobile' : 'assets/field';
}
function selectField() {
  const path = fieldPath();
  field.poster = path + (reduceMotion.matches ? '-still.jpg' : '.jpg');
  if (field.getAttribute('src') !== path+'.mp4') {
    field.src = path+'.mp4';
  }
}
let fieldVisible = true;
function runField() {
  if (reduceMotion.matches || !fieldVisible || document.hidden) {
    field.pause();
    return;
  }
  field.muted = true;
  field.play().catch(() => {
    // If the browser blocks playback, show the still frame without a play overlay.
    if (field.paused && fieldVisible && !document.hidden) {
      field.poster = fieldPath() + '-still.jpg';
      field.load();
    }
  });
}
reduceMotion.addEventListener('change', () => {
  selectField();
  if (reduceMotion.matches) field.load();
  runField();
});
document.addEventListener('visibilitychange',runField);
if ('IntersectionObserver' in window) {
  new IntersectionObserver(entries => {
    fieldVisible = entries[entries.length-1].isIntersecting;
    runField();
  }).observe(field);
}
portrait.addEventListener('change', () => { selectField(); runField(); });
selectField();
runField();
