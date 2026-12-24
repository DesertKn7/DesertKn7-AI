import type { VoiceExtractionOutput } from '../types/biometric';
import {
  buildMelFilterbank,
  dctTypeII,
  fft,
  l2Normalize,
  mean,
  stdDev,
} from './math';

export const VOICE_SAMPLE_RATE = 16000;
export const VOICE_EMBEDDING_DIM = 60; // 13 MFCC mean + 13 MFCC std + 13 delta mean + 13 delta std + 8 pitch/spectral stats

const FFT_SIZE = 512;
const HOP_SIZE = 256;
const NUM_MEL_FILTERS = 26;
const NUM_MFCC = 13;

let cachedFilterbank: Float32Array[] | null = null;
let cachedWindow: Float32Array | null = null;

function getMelFilterbank(): Float32Array[] {
  if (!cachedFilterbank) {
    cachedFilterbank = buildMelFilterbank(NUM_MEL_FILTERS, FFT_SIZE, VOICE_SAMPLE_RATE, 80, 7600);
  }
  return cachedFilterbank;
}

function getHammingWindow(): Float32Array {
  if (!cachedWindow) {
    const w = new Float32Array(FFT_SIZE);
    for (let i = 0; i < FFT_SIZE; i++) {
      w[i] = 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (FFT_SIZE - 1));
    }
    cachedWindow = w;
  }
  return cachedWindow;
}

/**
 * Resample mono PCM audio to 16kHz using linear interpolation.
 */
export function resampleTo16k(pcm: Float32Array, sourceRate: number): Float32Array {
  if (sourceRate === VOICE_SAMPLE_RATE || sourceRate <= 0) {
    return pcm;
  }
  const ratio = sourceRate / VOICE_SAMPLE_RATE;
  const outLength = Math.max(1, Math.floor(pcm.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(pcm.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = pcm[i0] * (1 - frac) + pcm[i1] * frac;
  }
  return out;
}

/**
 * Estimate fundamental frequency (F0 pitch in Hz) via normalized autocorrelation.
 */
function estimateFramePitch(frame: Float32Array, sampleRate: number): number {
  const minLag = Math.floor(sampleRate / 380); // ~380 Hz max F0
  const maxLag = Math.min(frame.length - 2, Math.floor(sampleRate / 70)); // ~70 Hz min F0

  let energy0 = 0;
  for (let i = 0; i < frame.length; i++) energy0 += frame[i] * frame[i];
  if (energy0 < 1e-5) return 0;

  const corrs = new Float32Array(maxLag + 1);
  let bestCorr = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let sum = 0;
    let e1 = 0;
    let e2 = 0;
    const limit = frame.length - lag;
    for (let i = 0; i < limit; i++) {
      const a = frame[i];
      const b = frame[i + lag];
      sum += a * b;
      e1 += a * a;
      e2 += b * b;
    }
    const denom = Math.sqrt(e1 * e2);
    if (denom > 1e-6) {
      const corr = sum / denom;
      corrs[lag] = corr;
      if (corr > bestCorr) {
        bestCorr = corr;
      }
    }
  }

  if (bestCorr < 0.36) return 0;

  // Pick the first local peak reaching at least 88% of bestCorr to prevent octave-halving errors
  const peakThreshold = bestCorr * 0.88;
  for (let lag = minLag + 1; lag < maxLag; lag++) {
    const c = corrs[lag];
    if (c >= peakThreshold && c >= corrs[lag - 1] && c >= corrs[lag + 1]) {
      return sampleRate / lag;
    }
  }

  // Fallback to global max lag
  let bestLag = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    if (corrs[lag] === bestCorr) {
      bestLag = lag;
      break;
    }
  }
  return bestLag > 0 ? sampleRate / bestLag : 0;
}

/**
 * Extract a deterministic 60-dim speaker voiceprint embedding from mono PCM audio.
 * Completely local, zero network calls.
 */
export function extractVoiceEmbeddingFromPcm(
  rawPcm: Float32Array,
  sampleRate = VOICE_SAMPLE_RATE,
): VoiceExtractionOutput {
  const start = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const pcm = resampleTo16k(rawPcm, sampleRate);
  const durationSec = pcm.length / VOICE_SAMPLE_RATE;

  // Normalize amplitude safely
  let maxAbs = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const normalized = new Float32Array(pcm.length);
  const gain = maxAbs > 1e-4 ? 0.9 / maxAbs : 1;
  for (let i = 0; i < pcm.length; i++) normalized[i] = pcm[i] * gain;

  // Pre-emphasis filter to enhance speaker formants
  const pre = new Float32Array(normalized.length);
  pre[0] = normalized[0];
  for (let i = 1; i < normalized.length; i++) {
    pre[i] = normalized[i] - 0.97 * normalized[i - 1];
  }

  const filterbank = getMelFilterbank();
  const win = getHammingWindow();
  const numBins = FFT_SIZE / 2 + 1;
  const binFreqStep = VOICE_SAMPLE_RATE / FFT_SIZE;

  const mfccFrames: number[][] = [];
  const pitches: number[] = [];
  const centroids: number[] = [];
  const rolloffs: number[] = [];
  const zcrs: number[] = [];
  const energies: number[] = [];
  const spectrogram: number[][] = [];

  let totalFrames = 0;
  let voicedFrames = 0;

  // Adaptive RMS threshold based on signal energy distribution
  const frameRmsList: number[] = [];
  for (let pos = 0; pos + FFT_SIZE <= normalized.length; pos += HOP_SIZE) {
    let e = 0;
    for (let i = 0; i < FFT_SIZE; i++) {
      const s = normalized[pos + i];
      e += s * s;
    }
    frameRmsList.push(Math.sqrt(e / FFT_SIZE));
  }
  const sortedRms = [...frameRmsList].sort((a, b) => a - b);
  const peakRms = sortedRms.length > 0 ? sortedRms[Math.floor(sortedRms.length * 0.9)] : 0;
  const vadThreshold = Math.max(0.018, peakRms * 0.16);

  // Estimate ambient noise floor per FFT bin from the quietest 15% of frames (spectral subtraction)
  const noiseFloor = new Float32Array(numBins);
  const frameEnergyPairs: Array<{ pos: number; rms: number }> = [];
  for (let pos = 0, fi = 0; pos + FFT_SIZE <= pre.length; pos += HOP_SIZE, fi++) {
    frameEnergyPairs.push({ pos, rms: frameRmsList[fi] ?? 0 });
  }
  frameEnergyPairs.sort((a, b) => a.rms - b.rms);
  const noiseSampleCount = Math.max(1, Math.min(12, Math.floor(frameEnergyPairs.length * 0.15)));
  const nReal = new Float32Array(FFT_SIZE);
  const nImag = new Float32Array(FFT_SIZE);
  if (frameEnergyPairs.length >= 6) {
    for (let s = 0; s < noiseSampleCount; s++) {
      const p0 = frameEnergyPairs[s].pos;
      for (let i = 0; i < FFT_SIZE; i++) {
        nReal[i] = pre[p0 + i] * win[i];
        nImag[i] = 0;
      }
      fft(nReal, nImag);
      for (let k = 0; k < numBins; k++) {
        noiseFloor[k] += (nReal[k] * nReal[k] + nImag[k] * nImag[k]) / noiseSampleCount;
      }
    }
  }

  const real = new Float32Array(FFT_SIZE);
  const imag = new Float32Array(FFT_SIZE);
  const rawFrame = new Float32Array(FFT_SIZE);

  for (let pos = 0, fi = 0; pos + FFT_SIZE <= pre.length; pos += HOP_SIZE, fi++) {
    totalFrames++;
    const rms = frameRmsList[fi] ?? 0;
    energies.push(rms);

    let zc = 0;
    for (let i = 0; i < FFT_SIZE; i++) {
      rawFrame[i] = normalized[pos + i];
      if (i > 0 && ((rawFrame[i] >= 0) !== (rawFrame[i - 1] >= 0))) zc++;
      real[i] = pre[pos + i] * win[i];
      imag[i] = 0;
    }
    const zcr = zc / FFT_SIZE;

    fft(real, imag);

    const power = new Float32Array(numBins);
    let totalPower = 0;
    let weightedFreq = 0;
    for (let k = 0; k < numBins; k++) {
      const rawP = real[k] * real[k] + imag[k] * imag[k];
      // Spectral subtraction with 10% spectral floor to prevent musical noise artifacts
      const p = Math.max(rawP * 0.1, rawP - noiseFloor[k] * 0.85);
      power[k] = p;
      totalPower += p;
      weightedFreq += k * binFreqStep * p;
    }

    // Mel log filterbank energies
    const melLog = new Float32Array(NUM_MEL_FILTERS);
    for (let f = 0; f < NUM_MEL_FILTERS; f++) {
      const weights = filterbank[f];
      let sum = 0;
      for (let k = 0; k < numBins; k++) {
        if (weights[k] > 0) sum += power[k] * weights[k];
      }
      melLog[f] = Math.log(Math.max(1e-8, sum));
    }

    // Downsampled spectrogram slice for UI visualization (keep up to 48 columns)
    if (spectrogram.length < 48 && totalFrames % Math.max(1, Math.floor(frameRmsList.length / 48)) === 0) {
      const slice = new Array<number>(NUM_MEL_FILTERS);
      for (let f = 0; f < NUM_MEL_FILTERS; f++) {
        slice[f] = Math.max(0, Math.min(1, (melLog[f] + 10) / 14));
      }
      spectrogram.push(slice);
    }

    // Higher-order SNR gating rejects breath, keyboard clicks, and steady fan hum
    const noiseRms = frameEnergyPairs.length > 0 ? frameEnergyPairs[0].rms : 0;
    const dynamicGate = Math.max(vadThreshold, noiseRms * 2.1);
    const isVoiced = rms >= dynamicGate && zcr < 0.34;
    if (!isVoiced) continue;

    voicedFrames++;
    const mfcc = dctTypeII(melLog, NUM_MFCC);
    // Downweight c0 (overall loudness) for volume/distance invariance
    mfcc[0] *= 0.25;
    mfccFrames.push(mfcc);

    const pitch = estimateFramePitch(rawFrame, VOICE_SAMPLE_RATE);
    if (pitch > 0) pitches.push(pitch);

    if (totalPower > 1e-8) {
      centroids.push(weightedFreq / totalPower);
      let cumulative = 0;
      const target = totalPower * 0.85;
      let rollHz = 0;
      for (let k = 0; k < numBins; k++) {
        cumulative += power[k];
        if (cumulative >= target) {
          rollHz = k * binFreqStep;
          break;
        }
      }
      rolloffs.push(rollHz);
    }
    zcrs.push(zcr);
  }

  // Fallback if clip is very short or quiet
  const activeFrames = mfccFrames.length > 0 ? mfccFrames : [new Array<number>(NUM_MFCC).fill(0)];

  // Compute MFCC mean + std
  const mfccMean = new Array<number>(NUM_MFCC).fill(0);
  const mfccStd = new Array<number>(NUM_MFCC).fill(0);
  for (let c = 0; c < NUM_MFCC; c++) {
    const col = activeFrames.map((f) => f[c]);
    const m = mean(col);
    mfccMean[c] = m;
    mfccStd[c] = stdDev(col, m);
  }

  // Compute delta MFCC mean + std
  const deltaFrames: number[][] = [];
  for (let t = 1; t < activeFrames.length - 1; t++) {
    const d = new Array<number>(NUM_MFCC);
    for (let c = 0; c < NUM_MFCC; c++) {
      d[c] = (activeFrames[t + 1][c] - activeFrames[t - 1][c]) * 0.5;
    }
    deltaFrames.push(d);
  }
  const activeDeltas = deltaFrames.length > 0 ? deltaFrames : [new Array<number>(NUM_MFCC).fill(0)];
  const deltaMean = new Array<number>(NUM_MFCC).fill(0);
  const deltaStd = new Array<number>(NUM_MFCC).fill(0);
  for (let c = 0; c < NUM_MFCC; c++) {
    const col = activeDeltas.map((f) => f[c]);
    const m = mean(col);
    deltaMean[c] = m;
    deltaStd[c] = stdDev(col, m);
  }

  // Pitch and spectral descriptors normalized to balanced numeric scale
  const pitchMean = pitches.length > 0 ? mean(pitches) : 155;
  const pitchStd = pitches.length > 1 ? stdDev(pitches, pitchMean) : 12;
  const centroidMean = centroids.length > 0 ? mean(centroids) : 1500;
  const centroidStd = centroids.length > 1 ? stdDev(centroids, centroidMean) : 300;
  const rolloffMean = rolloffs.length > 0 ? mean(rolloffs) : 3400;
  const zcrMean = zcrs.length > 0 ? mean(zcrs) : 0.08;
  const rmsMean = energies.length > 0 ? mean(energies) : 0.1;
  const voicedRatio = totalFrames > 0 ? voicedFrames / totalFrames : 0;

  // Assemble weighted 60-dim voiceprint with cepstral liftering to de-emphasize shared tilt
  const rawVec: number[] = [
    ...mfccMean.map((v, i) => v * (i === 0 ? 0.03 : i === 1 ? 0.08 : 0.28)),
    ...mfccStd.map((v, i) => v * (i === 0 ? 0.04 : 0.14)),
    ...deltaMean.map((v) => v * 0.18),
    ...deltaStd.map((v) => v * 0.14),
    ((pitchMean - 164) / 38) * 3.6,
    (pitchStd / 35) * 0.7,
    ((centroidMean - 1700) / 520) * 2.4,
    (centroidStd / 380) * 0.6,
    ((rolloffMean - 3400) / 880) * 2.0,
    ((zcrMean - 0.1) / 0.06) * 0.7,
    (rmsMean - 0.15) * 0.1,
    (voicedRatio - 0.5) * 0.3,
  ];

  // Compact waveform preview (64 samples)
  const waveform: number[] = [];
  const waveStep = Math.max(1, Math.floor(normalized.length / 64));
  for (let i = 0; i < 64; i++) {
    const startIdx = i * waveStep;
    let peak = 0;
    for (let j = 0; j < waveStep && startIdx + j < normalized.length; j++) {
      const a = Math.abs(normalized[startIdx + j]);
      if (a > peak) peak = a;
    }
    waveform.push(peak);
  }

  const quality = Math.max(
    0.2,
    Math.min(
      0.99,
      Math.min(1, durationSec / 1.4) * 0.35 +
        Math.min(1, voicedRatio / 0.6) * 0.4 +
        (pitches.length > 4 ? 0.25 : 0.08),
    ),
  );

  const end = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const latencyMs = Math.max(0.3, end - start);

  return {
    embedding: l2Normalize(rawVec),
    pitchHz: Math.round(pitchMean),
    durationSec: Number(durationSec.toFixed(2)),
    voicedRatio: Number(voicedRatio.toFixed(2)),
    rmsEnergy: Number(rmsMean.toFixed(3)),
    quality,
    latencyMs,
    spectrogram,
    waveform,
  };
}

/**
 * Decode an audio File / Blob completely offline using Web Audio API.
 */
export async function extractVoiceFromBlob(blob: Blob): Promise<VoiceExtractionOutput> {
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const arrayBuffer = await blob.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    const channelData = decoded.getChannelData(0);
    return extractVoiceEmbeddingFromPcm(channelData, decoded.sampleRate);
  } finally {
    await ctx.close().catch(() => {});
  }
}

/**
 * Deterministic offline formant-based voice waveform synthesizer.
 * Lets users test speaker identification immediately even without a microphone,
 * using real DSP feature extraction on physically distinct vocal-tract signals.
 */
export function synthesizeSpeakerPcm(params: {
  f0Hz: number;
  formants: [number, number, number];
  durationSec?: number;
  seed?: number;
  jitter?: number;
  speakingRate?: number;
}): Float32Array {
  const { f0Hz, formants, durationSec = 1.6, seed = 1, jitter = 0.04, speakingRate = 3.2 } = params;
  const totalSamples = Math.floor(VOICE_SAMPLE_RATE * durationSec);
  const out = new Float32Array(totalSamples);

  // Deterministic PRNG (Mulberry32)
  let s = seed >>> 0;
  const rand = () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  let phase = 0;
  const [f1, f2, f3] = formants;

  for (let i = 0; i < totalSamples; i++) {
    const t = i / VOICE_SAMPLE_RATE;

    // Natural syllable envelope with slight pauses
    const syll = 0.5 + 0.5 * Math.sin(2 * Math.PI * speakingRate * t + (seed % 7) * 0.4);
    const phraseFade = Math.min(1, t / 0.08) * Math.min(1, (durationSec - t) / 0.1);
    const env = Math.pow(syll, 0.85) * phraseFade;

    // Subtle intonation contour and vibrato
    const contour = 1 + jitter * Math.sin(2 * Math.PI * 1.15 * t + seed * 0.7) + 0.015 * Math.sin(2 * Math.PI * 5.2 * t);
    const instF0 = f0Hz * contour;
    phase += (2 * Math.PI * instF0) / VOICE_SAMPLE_RATE;

    // Glottal harmonic source shaped by three formant resonances
    let sample = 0;
    for (let h = 1; h <= 14; h++) {
      const freq = instF0 * h;
      if (freq > VOICE_SAMPLE_RATE / 2 - 200) break;
      const g1 = Math.exp(-Math.pow((freq - f1) / 210, 2));
      const g2 = Math.exp(-Math.pow((freq - f2) / 300, 2)) * 0.65;
      const g3 = Math.exp(-Math.pow((freq - f3) / 420, 2)) * 0.35;
      const tilt = 1 / Math.pow(h, 0.65);
      const gain = (g1 + g2 + g3 + 0.06) * tilt;
      sample += Math.sin(h * phase) * gain;
    }

    // Subtle breath noise for realism
    const noise = (rand() * 2 - 1) * 0.015;
    out[i] = Math.max(-1, Math.min(1, (sample * 0.32 + noise) * env));
  }

  return out;
}

/**
 * Play a PCM buffer locally via Web Audio API so users can audition voice samples.
 */
export function playPcmLocally(pcm: Float32Array, sampleRate = VOICE_SAMPLE_RATE): void {
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) return;
  const ctx = new AudioCtx();
  const buffer = ctx.createBuffer(1, pcm.length, sampleRate);
  buffer.getChannelData(0).set(pcm);
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  const gain = ctx.createGain();
  gain.gain.value = 0.25;
  src.connect(gain);
  gain.connect(ctx.destination);
  src.onended = () => {
    ctx.close().catch(() => {});
  };
  src.start();
}
