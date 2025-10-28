class MicCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.resampleBuffer = [];
    this.srcSampleRate = sampleRate; // context sample rate
    this.targetSampleRate = 16000;
    this.ratio = this.srcSampleRate / this.targetSampleRate;
    this.acc = 0;
    this.paused = false;
    this.port.onmessage = (e) => {
      if (e.data && e.data.type === 'pause') this.paused = true;
      if (e.data && e.data.type === 'resume') this.paused = false;
    };
  }

  process(inputs) {
    if (this.paused) return true;
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch = input[0];
    if (!ch) return true;

    // Resample to 16k using simple accumulator (low latency)
    for (let i = 0; i < ch.length; i++) {
      this.acc += 1;
      while (this.acc >= this.ratio) {
        const s = ch[i];
        const sample = Math.max(-1, Math.min(1, s));
        const i16 = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
        this.resampleBuffer.push(i16);
        this.acc -= this.ratio;
      }
    }

    // Send in ~20ms chunks
    const samplesPerChunk = 16000 * 0.02; // 320 samples
    if (this.resampleBuffer.length >= samplesPerChunk) {
      const chunk = new Int16Array(this.resampleBuffer.splice(0, samplesPerChunk));
      this.port.postMessage(chunk.buffer, [chunk.buffer]);
    }

    return true;
  }
}

registerProcessor('mic-capture', MicCaptureProcessor);


