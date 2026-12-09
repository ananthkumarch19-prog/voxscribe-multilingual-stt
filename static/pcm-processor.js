/**
 * AudioWorkletProcessor that resamples microphone input to 16kHz Int16 mono PCM
 * and sends ~256ms chunks to the main thread for WebSocket streaming.
 */
class PCM16Processor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetRate = (options.processorOptions && options.processorOptions.targetSampleRate) || 16000;
    this.inputRate = sampleRate;
    this.chunkSize = 4096; // 256ms at 16kHz
    this.outBuffer = new Int16Array(this.chunkSize);
    this.outIndex = 0;
    this.phase = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }

    const channel = input[0];
    const ratio = this.inputRate / this.targetRate;

    // Compute RMS for live visualizer
    let sumSq = 0;
    for (let i = 0; i < channel.length; i++) {
      sumSq += channel[i] * channel[i];
    }
    const rms = Math.sqrt(sumSq / channel.length);

    while (this.phase < channel.length) {
      const idx = Math.floor(this.phase);
      const frac = this.phase - idx;
      const s0 = channel[idx];
      const s1 = idx + 1 < channel.length ? channel[idx + 1] : s0;
      const sample = s0 + (s1 - s0) * frac;
      const clamped = Math.max(-1, Math.min(1, sample));
      this.outBuffer[this.outIndex++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;

      if (this.outIndex >= this.chunkSize) {
        const payload = this.outBuffer.slice(0);
        this.port.postMessage({ pcm: payload.buffer, rms }, [payload.buffer]);
        this.outIndex = 0;
      }
      this.phase += ratio;
    }
    this.phase -= channel.length;
    return true;
  }
}

registerProcessor("pcm16-processor", PCM16Processor);
