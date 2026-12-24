/**
 * Pure numerical DSP and linear algebra utilities for local offline inference.
 * Zero external dependencies.
 */

export function l2Normalize(vec: Float32Array | number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq);
  const out = new Array<number>(vec.length);
  if (norm < 1e-10) {
    out.fill(0);
    return out;
  }
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] / norm;
  }
  return out;
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const x = a[i];
    const y = b[i];
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom < 1e-10) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

export function averageEmbeddings(embeddings: number[][]): number[] {
  if (embeddings.length === 0) return [];
  const dim = embeddings[0].length;
  const sum = new Float32Array(dim);
  for (let e = 0; e < embeddings.length; e++) {
    const vec = embeddings[e];
    for (let i = 0; i < dim && i < vec.length; i++) {
      sum[i] += vec[i];
    }
  }
  for (let i = 0; i < dim; i++) {
    sum[i] /= embeddings.length;
  }
  return l2Normalize(sum);
}

/**
 * Update a running centroid embedding with one new L2-normalized sample.
 */
export function updateCentroid(
  existing: number[] | null,
  existingCount: number,
  nextSample: number[],
): number[] {
  if (!existing || existing.length === 0 || existingCount <= 0) {
    return l2Normalize(nextSample);
  }
  const dim = Math.min(existing.length, nextSample.length);
  const combined = new Float32Array(dim);
  const total = existingCount + 1;
  for (let i = 0; i < dim; i++) {
    combined[i] = (existing[i] * existingCount + nextSample[i]) / total;
  }
  return l2Normalize(combined);
}

/**
 * In-place iterative Radix-2 Cooley-Tukey FFT.
 * `real` and `imag` must have identical power-of-two lengths.
 */
export function fft(real: Float32Array, imag: Float32Array): void {
  const n = real.length;
  if (n <= 1) return;

  // Bit-reversal permutation
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = real[i];
      const ti = imag[i];
      real[i] = real[j];
      imag[i] = imag[j];
      real[j] = tr;
      imag[j] = ti;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const angleStep = (-2 * Math.PI) / size;
    const wMulR = Math.cos(angleStep);
    const wMulI = Math.sin(angleStep);

    for (let start = 0; start < n; start += size) {
      let wr = 1;
      let wi = 0;
      for (let k = 0; k < half; k++) {
        const evenIdx = start + k;
        const oddIdx = evenIdx + half;
        const or = real[oddIdx] * wr - imag[oddIdx] * wi;
        const oi = real[oddIdx] * wi + imag[oddIdx] * wr;
        real[oddIdx] = real[evenIdx] - or;
        imag[oddIdx] = imag[evenIdx] - oi;
        real[evenIdx] += or;
        imag[evenIdx] += oi;
        const nextWr = wr * wMulR - wi * wMulI;
        wi = wr * wMulI + wi * wMulR;
        wr = nextWr;
      }
    }
  }
}

export function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

export function melToHz(mel: number): number {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

export function buildMelFilterbank(
  numFilters: number,
  fftSize: number,
  sampleRate: number,
  minFreqHz = 80,
  maxFreqHz = 7600,
): Float32Array[] {
  const nyquist = sampleRate / 2;
  const clampedMax = Math.min(maxFreqHz, nyquist);
  const minMel = hzToMel(minFreqHz);
  const maxMel = hzToMel(clampedMax);
  const numBins = fftSize / 2 + 1;

  const melPoints = new Float32Array(numFilters + 2);
  for (let i = 0; i < numFilters + 2; i++) {
    melPoints[i] = minMel + ((maxMel - minMel) * i) / (numFilters + 1);
  }

  const binPoints = new Int32Array(numFilters + 2);
  for (let i = 0; i < numFilters + 2; i++) {
    const hz = melToHz(melPoints[i]);
    binPoints[i] = Math.min(numBins - 1, Math.max(0, Math.floor(((fftSize + 1) * hz) / sampleRate)));
  }

  const bank: Float32Array[] = [];
  for (let f = 1; f <= numFilters; f++) {
    const weights = new Float32Array(numBins);
    const left = binPoints[f - 1];
    const center = Math.max(left + 1, binPoints[f]);
    const right = Math.max(center + 1, binPoints[f + 1]);

    for (let k = left; k < center && k < numBins; k++) {
      weights[k] = (k - left) / (center - left);
    }
    for (let k = center; k <= right && k < numBins; k++) {
      weights[k] = (right - k) / (right - center);
    }
    bank.push(weights);
  }
  return bank;
}

export function dctTypeII(input: number[] | Float32Array, numCoeffs: number): number[] {
  const n = input.length;
  const out = new Array<number>(numCoeffs);
  const factor = Math.PI / n;
  for (let k = 0; k < numCoeffs; k++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += input[i] * Math.cos(factor * (i + 0.5) * k);
    }
    out[k] = sum;
  }
  return out;
}

/**
 * Compute 1D DCT-II matrix of a square patch (2D separable low-freq coefficients).
 */
export function patchDct2D(patch: Float32Array, size: number, keep: number): number[] {
  const temp = new Float32Array(size * keep);
  const factor = Math.PI / size;

  for (let y = 0; y < size; y++) {
    const rowOff = y * size;
    for (let u = 0; u < keep; u++) {
      let sum = 0;
      for (let x = 0; x < size; x++) {
        sum += patch[rowOff + x] * Math.cos(factor * (x + 0.5) * u);
      }
      temp[y * keep + u] = sum;
    }
  }

  const out: number[] = [];
  for (let v = 0; v < keep; v++) {
    for (let u = 0; u < keep; u++) {
      if (u === 0 && v === 0) continue; // drop DC illumination term
      let sum = 0;
      for (let y = 0; y < size; y++) {
        sum += temp[y * keep + u] * Math.cos(factor * (y + 0.5) * v);
      }
      out.push(sum / (size * size));
    }
  }
  return out;
}

export function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return sum / values.length;
}

export function stdDev(values: number[], mu?: number): number {
  if (values.length < 2) return 0;
  const m = mu ?? mean(values);
  let sumSq = 0;
  for (let i = 0; i < values.length; i++) {
    const d = values[i] - m;
    sumSq += d * d;
  }
  return Math.sqrt(sumSq / values.length);
}
