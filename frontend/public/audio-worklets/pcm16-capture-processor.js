class Pcm16CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._stopped = false;
    this._phase = 0;
    this._prevSample = 0;
    this._hasPrev = false;
    this._targetRate = 16000;
    this._batchTargetSamples = 1600;
    this._pending = [];
    this.port.onmessage = (event) => {
      if (event.data && event.data.type === "stop") {
        this._stopped = true;
        this._flushPending();
        this.port.postMessage({ type: "flushed" });
      }
    };
  }

  _flushPending() {
    if (this._pending.length === 0) return;
    const pcm16 = new Int16Array(this._pending);
    let sumSq = 0;
    for (let i = 0; i < pcm16.length; i += 1) {
      const norm = pcm16[i] / 0x8000;
      sumSq += norm * norm;
    }
    const rms = Math.sqrt(sumSq / pcm16.length);
    this._pending = [];
    this.port.postMessage({ type: "pcm16", buffer: pcm16.buffer, rms }, [pcm16.buffer]);
  }

  process(inputs) {
    if (this._stopped) return false;
    const channel = inputs[0] && inputs[0][0];
    if (!channel || channel.length === 0) return true;
    const step = sampleRate / this._targetRate;
    let pos = this._phase;
    while (pos < channel.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 =
        idx === 0 && pos < 0 && this._hasPrev ? this._prevSample : channel[Math.max(0, idx)];
      const s1 = idx + 1 < channel.length ? channel[idx + 1] : s0;
      const sample = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
      this._pending.push(sample < 0 ? Math.round(sample * 0x8000) : Math.round(sample * 0x7fff));
      pos += step;
      if (this._pending.length >= this._batchTargetSamples) {
        this._flushPending();
      }
    }
    this._phase = pos - channel.length;
    this._prevSample = channel[channel.length - 1];
    this._hasPrev = true;
    return true;
  }
}

registerProcessor("pcm16-capture-processor", Pcm16CaptureProcessor);
