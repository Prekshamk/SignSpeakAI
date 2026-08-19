// ---------------------------------------------------------------- HERO SIGNATURE ANIMATION
(function buildHeroRig() {
  // A small stylised "hand" made of dots + connecting lines (not a real
  // hand-tracking overlay, just the hero's visual signature), echoing
  // the landmark-skeleton the camera panel draws for real.
  const points = [
    [110, 190], [90, 150], [95, 100], [100, 60],
    [70, 150], [65, 95], [60, 55],
    [110, 150], [110, 85], [110, 45],
    [150, 155], [155, 100], [158, 62],
    [185, 165], [195, 120], [200, 90],
  ];
  const bones = [
    [0, 1], [1, 2], [2, 3],
    [0, 4], [4, 5], [5, 6],
    [0, 7], [7, 8], [8, 9],
    [0, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15],
  ];
  const g = document.getElementById('handDots');
  if (!g) return;

  bones.forEach(([a, b], i) => {
    const [x1, y1] = points[a];
    const [x2, y2] = points[b];
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', x1); line.setAttribute('y1', y1);
    line.setAttribute('x2', x2); line.setAttribute('y2', y2);
    line.style.opacity = 0;
    line.style.animation = `dot-fade 0.4s ease forwards ${0.15 + i * 0.03}s`;
    g.appendChild(line);
  });
  points.forEach(([x, y], i) => {
    const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('r', 4.5);
    c.setAttribute('fill', '#9B7BFF');
    c.style.opacity = 0;
    c.style.animation = `dot-fade 0.35s ease forwards ${i * 0.03}s`;
    g.appendChild(c);
  });

  const wave = document.getElementById('waveform');
  for (let i = 0; i < 14; i++) {
    const bar = document.createElement('span');
    bar.style.animationDelay = `${(i * 0.09).toFixed(2)}s`;
    wave.appendChild(bar);
  }
})();

// ---------------------------------------------------------------- MODEL STATUS
(function loadStatus() {
  const el = document.getElementById('modelStatus');
  fetch('/api/status').then(r => r.json()).then(data => {
    if (data.model_ready) {
      el.textContent = `model ready · ${data.labels.length} signs`;
      el.classList.add('is-ready');
    } else {
      el.textContent = 'rule-based gestures only';
      el.classList.add('is-rulesonly');
    }
  }).catch(() => { el.textContent = 'backend offline'; });
})();

// ---------------------------------------------------------------- TABS
const tabs = document.querySelectorAll('.tab');
const panels = document.querySelectorAll('.panel');
function activateTab(name) {
  tabs.forEach(t => t.classList.toggle('is-active', t.dataset.tab === name));
  panels.forEach(p => p.classList.toggle('is-active', p.id === `panel-${name}`));
}
tabs.forEach(t => t.addEventListener('click', () => activateTab(t.dataset.tab)));
document.querySelectorAll('[data-tab-target]').forEach(el => {
  el.addEventListener('click', () => activateTab(el.dataset.tabTarget));
});

// ---------------------------------------------------------------- SIGN -> TEXT & AUDIO
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const octx = overlay.getContext('2d');
const camBtn = document.getElementById('camBtn');
const cameraBadge = document.getElementById('cameraBadge');
const predictionValue = document.getElementById('predictionValue');
const predictionSource = document.getElementById('predictionSource');
const transcript = document.getElementById('transcript');
const speakToggle = document.getElementById('speakToggle');

let stream = null;
let captureTimer = null;
let lastSpoken = '';
const captureCanvas = document.createElement('canvas');

function speak(text) {
  if (!speakToggle.checked || !('speechSynthesis' in window)) return;
  const utter = new SpeechSynthesisUtterance(text);
  utter.rate = 1.0;
  window.speechSynthesis.speak(utter);
}

function logTranscript(text) {
  const hint = transcript.querySelector('.transcript__hint');
  if (hint) hint.remove();
  const line = document.createElement('p');
  line.className = 'transcript__line';
  const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  line.innerHTML = `<span>${time}</span>${text}`;
  transcript.prepend(line);
}

function drawLandmarks(points) {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (!points || !points.length) return;
  octx.fillStyle = '#35E0C4';
  points.forEach(p => {
    // video is mirrored via CSS transform, so mirror the x coordinate too
    const x = (1 - p.x) * overlay.width;
    const y = p.y * overlay.height;
    octx.beginPath();
    octx.arc(x, y, 4, 0, Math.PI * 2);
    octx.fill();
  });
}

async function captureAndPredict() {
  if (!stream || video.readyState < 2) return;
  captureCanvas.width = video.videoWidth;
  captureCanvas.height = video.videoHeight;
  const cctx = captureCanvas.getContext('2d');
  cctx.drawImage(video, 0, 0);
  const dataUrl = captureCanvas.toDataURL('image/jpeg', 0.7);

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataUrl }),
    });
    const data = await res.json();

    drawLandmarks(data.points);

    if (data.prediction) {
      predictionValue.textContent = data.prediction;
      predictionSource.textContent = data.source === 'model' ? 'from trained model' : 'rule-based gesture';
      if (data.prediction !== lastSpoken) {
        speak(data.prediction);
        logTranscript(data.prediction);
        lastSpoken = data.prediction;
      }
    } else {
      predictionValue.textContent = '—';
      predictionSource.textContent = '';
      lastSpoken = '';
    }
  } catch (e) {
    // transient network hiccup; ignore and try again next tick
  }
}

camBtn.addEventListener('click', async () => {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
    clearInterval(captureTimer);
    video.srcObject = null;
    camBtn.textContent = 'Start camera';
    cameraBadge.textContent = 'camera off';
    cameraBadge.classList.remove('is-live');
    return;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    camBtn.textContent = 'Stop camera';
    cameraBadge.textContent = 'live';
    cameraBadge.classList.add('is-live');

    video.addEventListener('loadedmetadata', () => {
      overlay.width = video.clientWidth;
      overlay.height = video.clientHeight;
    }, { once: true });

    captureTimer = setInterval(captureAndPredict, 700);
  } catch (e) {
    cameraBadge.textContent = 'camera permission denied';
  }
});

// ---------------------------------------------------------------- VOICE/TEXT -> SIGN
const textInput = document.getElementById('textInput');
const playTextBtn = document.getElementById('playTextBtn');
const micBtn = document.getElementById('micBtn');
const voiceNote = document.getElementById('voiceNote');
const signCardImg = document.getElementById('signCardImg');
const signStageEmpty = document.getElementById('signStageEmpty');
const tokenTrack = document.getElementById('tokenTrack');

async function playTokenSequence(tokens) {
  tokenTrack.innerHTML = '';
  const chips = tokens.filter(t => t !== ' ').map(t => {
    const chip = document.createElement('span');
    chip.textContent = t;
    tokenTrack.appendChild(chip);
    return chip;
  });

  let chipIndex = 0;
  for (const token of tokens) {
    if (token === ' ') {
      await new Promise(r => setTimeout(r, 400));
      continue;
    }
    const chip = chips[chipIndex++];
    tokenTrack.querySelectorAll('span').forEach(s => s.classList.remove('is-current'));
    chip.classList.add('is-current');

    signCardImg.src = `/api/sign-card/${encodeURIComponent(token)}?t=${Date.now()}`;
    signCardImg.classList.add('is-visible');
    signStageEmpty.style.display = 'none';

    await new Promise(r => setTimeout(r, 1100));
    chip.classList.remove('is-current');
    chip.classList.add('is-done');
  }
}

async function playText(text) {
  if (!text.trim()) return;
  const res = await fetch('/api/text-to-sign', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
  const data = await res.json();
  if (!data.tokens || !data.tokens.length) return;
  await playTokenSequence(data.tokens);
}

playTextBtn.addEventListener('click', () => playText(textInput.value));

micBtn.addEventListener('click', () => {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    voiceNote.textContent = 'Speech input isn\'t supported in this browser — try Chrome, or type instead.';
    return;
  }
  const recognizer = new SpeechRecognition();
  recognizer.lang = 'en-US';
  recognizer.interimResults = false;

  voiceNote.textContent = '🎤 Listening…';
  micBtn.disabled = true;

  recognizer.onresult = (event) => {
    const text = event.results[0][0].transcript;
    textInput.value = text;
    voiceNote.textContent = `Heard: "${text}"`;
    playText(text);
  };
  recognizer.onerror = () => {
    voiceNote.textContent = 'Could not hear you clearly — try again or type instead.';
  };
  recognizer.onend = () => { micBtn.disabled = false; };

  recognizer.start();
});
