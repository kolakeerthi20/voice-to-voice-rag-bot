const q = document.getElementById('query');
const send = document.getElementById('send');
const statusEl = document.getElementById('status');
const messages = document.getElementById('messages');
const micBtn = document.getElementById('mic');
const player = document.getElementById('player');

send?.addEventListener('click', async () => {
  const query = q.value.trim();
  if (!query) return;
  addBubble(query, 'user');
  q.value = '';
  const res = await fetch('/rag/query', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query }) });
  const data = await res.json();
  addBubble(data.answer || '(no answer)', 'bot');
  messages.scrollTop = messages.scrollHeight;
});

function addBubble(text, who) {
  const div = document.createElement('div');
  div.className = `bubble ${who}`;
  div.textContent = text;
  messages.appendChild(div);
}

let ws;
let audioCtx;
let workletNode;
let micStream;
let isSpeaking = false;

micBtn?.addEventListener('click', async () => {
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    ws = new WebSocket(`ws://${location.host}/voice/ws`);

    ws.onopen = async () => {
      statusEl.textContent = 'Connected';
      micBtn.disabled = true;

      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      await audioCtx.audioWorklet.addModule('/static/mic-worklet.js');

      const source = audioCtx.createMediaStreamSource(micStream);
      workletNode = new AudioWorkletNode(audioCtx, 'mic-capture');
      workletNode.port.onmessage = (event) => {
        if (ws && ws.readyState === WebSocket.OPEN) ws.send(event.data);
      };
      source.connect(workletNode);
      // do not connect to destination (avoid echo)
    };

    ws.onmessage = async (event) => {
      if (event.data instanceof Blob) {
        console.log('Received audio blob:', event.data.size, 'bytes');
        const blob = new Blob([event.data], { type: 'audio/wav' });
        const url = URL.createObjectURL(blob);
        player.src = url;
        isSpeaking = true;
        if (workletNode) workletNode.port.postMessage({ type: 'pause' });
        await player.play().catch(e => console.error('Audio play error:', e));
        player.onended = () => {
          isSpeaking = false;
          if (workletNode) workletNode.port.postMessage({ type: 'resume' });
        };
        return;
      }
      const data = JSON.parse(event.data);
      switch (data.type) {
        case 'ready': statusEl.textContent = 'Ready'; break;
        case 'listening': statusEl.textContent = 'Listening'; break;
        case 'processing': statusEl.textContent = 'Processing'; break;
        case 'transcript': addBubble(data.text, 'user'); break;
        case 'answer': addBubble(data.text, 'bot'); break;
        case 'speaking':
          isSpeaking = true;
          if (workletNode) workletNode.port.postMessage({ type: 'pause' });
          break;
        case 'audio_complete': statusEl.textContent = 'Done'; break;
        case 'error': statusEl.textContent = `Error: ${data.message}`; break;
      }
    };

    // Barge-in: if user starts talking, stop current playback and notify server
    const bargeHandler = () => {
      if (isSpeaking && !player.paused) {
        try { player.pause(); } catch {}
        isSpeaking = false;
        if (workletNode) workletNode.port.postMessage({ type: 'resume' });
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'barge' }));
        }
      }
    };
    // Heuristic: resume mic and notify on first captured chunk while speaking
    if (workletNode) {
      workletNode.port.onmessage = (event) => {
        if (isSpeaking) bargeHandler();
        if (ws && ws.readyState === WebSocket.OPEN) ws.send(event.data);
      };
    }

    ws.onclose = () => {
      statusEl.textContent = 'Disconnected';
      micBtn.disabled = false;
      if (workletNode) workletNode.disconnect();
      if (audioCtx) audioCtx.close();
      if (micStream) micStream.getTracks().forEach(t => t.stop());
    };
  } catch (e) {
    statusEl.textContent = 'Mic error: ' + e.message;
  }
});


