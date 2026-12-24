import type { BoundingBox, FaceExtractionOutput } from '../types/biometric';
import { l2Normalize, patchDct2D } from './math';

export const FACE_PATCH_SIZE = 64;
export const FACE_EMBEDDING_DIM = 207; // 128 HOG + 63 DCT-2D (8x8 minus DC) + 16 spatial luminance/symmetry

/**
 * Pure TypeScript face region detector using YCbCr skin chrominance + central prior.
 * Runs in < 3 ms on a downsampled RGBA buffer with zero external models.
 */
export function detectFaceBoxFromRgba(
  data: Uint8ClampedArray,
  width: number,
  height: number,
): BoundingBox {
  if (width <= 0 || height <= 0 || data.length < width * height * 4) {
    return { x: 0.22, y: 0.14, width: 0.56, height: 0.64, confidence: 0.5 };
  }

  // Analyze on a coarse stride grid for very low latency
  const step = Math.max(1, Math.floor(Math.min(width, height) / 64));
  let sumX = 0;
  let sumY = 0;
  let sumXX = 0;
  let sumYY = 0;
  let totalW = 0;
  let skinCount = 0;
  let totalCount = 0;

  for (let y = Math.floor(height * 0.08); y < Math.floor(height * 0.88); y += step) {
    const ny = y / height;
    for (let x = Math.floor(width * 0.1); x < Math.floor(width * 0.9); x += step) {
      const nx = x / width;
      const idx = (y * width + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];

      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;

      totalCount++;

      // Inclusive YCbCr skin locus across diverse skin tones
      const isSkin =
        luma > 35 &&
        luma < 245 &&
        cb >= 74 &&
        cb <= 132 &&
        cr >= 130 &&
        cr <= 182;

      if (isSkin) {
        // Gentle spatial prior favoring head-and-shoulders framing
        const dx = nx - 0.5;
        const dy = ny - 0.42;
        const spatialPrior = Math.exp(-(dx * dx) / 0.16 - (dy * dy) / 0.2);
        const w = spatialPrior;
        sumX += nx * w;
        sumY += ny * w;
        sumXX += nx * nx * w;
        sumYY += ny * ny * w;
        totalW += w;
        skinCount++;
      }
    }
  }

  const ratio = totalCount > 0 ? skinCount / totalCount : 0;
  if (totalW < 2.5 || ratio < 0.03) {
    // Fallback to centered portrait reticle
    return {
      x: 0.26,
      y: 0.16,
      width: 0.48,
      height: 0.56,
      confidence: Math.max(0.28, Math.min(0.65, ratio * 8 + 0.25)),
    };
  }

  const cx = sumX / totalW;
  const cy = sumY / totalW;
  const varX = Math.max(0.008, sumXX / totalW - cx * cx);
  const varY = Math.max(0.01, sumYY / totalW - cy * cy);

  const boxW = Math.min(0.76, Math.max(0.32, Math.sqrt(varX) * 3.1));
  const boxH = Math.min(0.8, Math.max(0.38, Math.sqrt(varY) * 3.15));

  // Keep slight headroom padding
  const x = Math.max(0.04, Math.min(0.96 - boxW, cx - boxW / 2));
  const y = Math.max(0.04, Math.min(0.96 - boxH, cy - boxH * 0.53));
  const confidence = Math.max(0.55, Math.min(0.98, 0.52 + Math.min(ratio, 0.35) * 1.3));

  return { x, y, width: boxW, height: boxH, confidence };
}

/**
 * Fast connected-component multi-face region detector on a YCbCr skin mask.
 * Returns normalized [0..1] bounding boxes sorted left-to-right for live square overlays.
 */
export function detectMultipleFaceBoxesFromRgba(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  maxFaces = 6,
): BoundingBox[] {
  if (width <= 0 || height <= 0 || data.length < width * height * 4) {
    return [];
  }

  // Coarse grid (~64px max dimension) for sub-2ms per-frame tracking
  const scale = Math.min(1, 64 / Math.max(width, height));
  const gw = Math.max(12, Math.round(width * scale));
  const gh = Math.max(12, Math.round(height * scale));
  const mask = new Uint8Array(gw * gh);

  for (let gy = 0; gy < gh; gy++) {
    const sy = Math.min(height - 1, Math.floor((gy / gh) * height));
    for (let gx = 0; gx < gw; gx++) {
      const sx = Math.min(width - 1, Math.floor((gx / gw) * width));
      const idx = (sy * width + sx) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];

      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;

      if (
        luma > 35 &&
        luma < 245 &&
        cb >= 74 &&
        cb <= 132 &&
        cr >= 130 &&
        cr <= 182
      ) {
        mask[gy * gw + gx] = 1;
      }
    }
  }

  const visited = new Uint8Array(gw * gh);
  const stackX = new Int16Array(gw * gh);
  const stackY = new Int16Array(gw * gh);
  const minCells = Math.max(14, Math.round(gw * gh * 0.012));
  const candidates: Array<BoundingBox & { area: number }> = [];

  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const startIdx = y * gw + x;
      if (!mask[startIdx] || visited[startIdx]) continue;

      let top = 0;
      stackX[top] = x;
      stackY[top] = y;
      top++;
      visited[startIdx] = 1;

      let count = 0;
      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;

      while (top > 0) {
        top--;
        const cx = stackX[top];
        const cy = stackY[top];
        count++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        // 4-connected neighbors
        if (cx > 0) {
          const ni = cy * gw + (cx - 1);
          if (mask[ni] && !visited[ni]) {
            visited[ni] = 1;
            stackX[top] = cx - 1;
            stackY[top] = cy;
            top++;
          }
        }
        if (cx < gw - 1) {
          const ni = cy * gw + (cx + 1);
          if (mask[ni] && !visited[ni]) {
            visited[ni] = 1;
            stackX[top] = cx + 1;
            stackY[top] = cy;
            top++;
          }
        }
        if (cy > 0) {
          const ni = (cy - 1) * gw + cx;
          if (mask[ni] && !visited[ni]) {
            visited[ni] = 1;
            stackX[top] = cx;
            stackY[top] = cy - 1;
            top++;
          }
        }
        if (cy < gh - 1) {
          const ni = (cy + 1) * gw + cx;
          if (mask[ni] && !visited[ni]) {
            visited[ni] = 1;
            stackX[top] = cx;
            stackY[top] = cy + 1;
            top++;
          }
        }
      }

      if (count < minCells) continue;

      const bw = (maxX - minX + 1) / gw;
      const bh = (maxY - minY + 1) / gh;
      const aspect = bw / Math.max(0.01, bh);
      // Skip extreme horizontal/vertical background strips (e.g. desks, walls)
      if (aspect < 0.35 || aspect > 2.4) continue;
      const fillRatio = count / Math.max(1, (maxX - minX + 1) * (maxY - minY + 1));
      if (fillRatio < 0.3) continue;

      // Keep modest padding around the face blob
      const padX = bw * 0.1;
      const padY = bh * 0.1;
      const nx = Math.max(0.01, minX / gw - padX);
      const ny = Math.max(0.01, minY / gh - padY);
      const nw = Math.min(0.98 - nx, bw + padX * 2);
      const nh = Math.min(0.98 - ny, bh + padY * 2);

      // Avoid treating an entire frame filled with warm light/wall as a single face
      if (nw > 0.88 && nh > 0.88) continue;

      candidates.push({
        x: nx,
        y: ny,
        width: nw,
        height: nh,
        confidence: Math.max(0.5, Math.min(0.95, 0.45 + fillRatio * 0.55)),
        area: nw * nh,
      });
    }
  }

  candidates.sort((a, b) => b.area - a.area);
  return candidates
    .slice(0, maxFaces)
    .sort((a, b) => a.x - b.x)
    .map(({ x, y, width: w, height: h, confidence }) => ({ x, y, width: w, height: h, confidence }));
}

export interface SquareRect {
  x: number;
  y: number;
  size: number;
}

/**
 * Projects a normalized [0..1] face box onto a CSS `object-cover` viewport and returns
 * a crisp centered square in viewport pixel coordinates (optionally horizontally mirrored).
 */
export function computeSquareCoverRect(
  box: BoundingBox,
  srcW: number,
  srcH: number,
  viewW: number,
  viewH: number,
  mirror = false,
): SquareRect {
  const safeSrcW = Math.max(1, srcW);
  const safeSrcH = Math.max(1, srcH);
  const safeViewW = Math.max(1, viewW);
  const safeViewH = Math.max(1, viewH);

  const scale = Math.max(safeViewW / safeSrcW, safeViewH / safeSrcH);
  const drawW = safeSrcW * scale;
  const drawH = safeSrcH * scale;
  const offsetX = (safeViewW - drawW) / 2;
  const offsetY = (safeViewH - drawH) / 2;

  const rawX = offsetX + box.x * drawW;
  const rawY = offsetY + box.y * drawH;
  const rawW = box.width * drawW;
  const rawH = box.height * drawH;

  const cx = mirror ? safeViewW - (rawX + rawW / 2) : rawX + rawW / 2;
  const cy = rawY + rawH / 2;
  const maxSide = Math.max(16, Math.min(safeViewW, safeViewH) - 8);
  const size = Math.max(24, Math.min(maxSide, Math.max(rawW, rawH)));

  const x = Math.max(2, Math.min(safeViewW - size - 2, cx - size / 2));
  const y = Math.max(2, Math.min(safeViewH - size - 2, cy - size / 2));
  return { x, y, size };
}

/**
 * Projects a normalized [0..1] landmark coordinate onto CSS `object-cover` viewport pixels.
 */
export function projectPointCover(
  pt: { x: number; y: number },
  srcW: number,
  srcH: number,
  viewW: number,
  viewH: number,
  mirror = false,
): { x: number; y: number } {
  const safeSrcW = Math.max(1, srcW);
  const safeSrcH = Math.max(1, srcH);
  const safeViewW = Math.max(1, viewW);
  const safeViewH = Math.max(1, viewH);

  const scale = Math.max(safeViewW / safeSrcW, safeViewH / safeSrcH);
  const drawW = safeSrcW * scale;
  const drawH = safeSrcH * scale;
  const offsetX = (safeViewW - drawW) / 2;
  const offsetY = (safeViewH - drawH) / 2;

  const rawX = offsetX + pt.x * drawW;
  const rawY = offsetY + pt.y * drawH;
  return {
    x: mirror ? safeViewW - rawX : rawX,
    y: rawY,
  };
}


/**
 * Pure descriptor extraction from a 64x64 RGBA aligned face crop.
 * Combines HOG (structure/contours), 2D DCT (global facial geometry), and
 * normalized regional luminance/contrast ratios. Zero-centered for cosine matching.
 */
export function extractFaceDescriptorFromPatch(
  rgbaPatch: Uint8ClampedArray,
  size = FACE_PATCH_SIZE,
): { embedding: number[]; quality: number; livenessHint: number } {
  const gray = new Float32Array(size * size);
  let meanL = 0;

  for (let i = 0; i < size * size; i++) {
    const idx = i * 4;
    const g = 0.299 * rgbaPatch[idx] + 0.587 * rgbaPatch[idx + 1] + 0.114 * rgbaPatch[idx + 2];
    gray[i] = g;
    meanL += g;
  }
  meanL /= size * size;

  let varL = 0;
  for (let i = 0; i < gray.length; i++) {
    const d = gray[i] - meanL;
    varL += d * d;
  }
  const stdL = Math.sqrt(varL / gray.length);
  const safeStd = Math.max(12, stdL);

  // Illumination-normalized patch (zero mean, unit variance) with elliptical center mask
  // so uniform studio backgrounds around box edges do not inflate cross-person similarity.
  const normPatch = new Float32Array(size * size);
  const half = (size - 1) / 2;
  for (let y = 0; y < size; y++) {
    const dy = (y - half) / (half * 0.92);
    for (let x = 0; x < size; x++) {
      const dx = (x - half) / (half * 0.78);
      const r2 = dx * dx + dy * dy;
      const windowWeight = Math.exp(-r2 * 0.85);
      const idx = y * size + x;
      normPatch[idx] = ((gray[idx] - meanL) / safeStd) * windowWeight;
    }
  }

  // 1. Histogram of Oriented Gradients: 4x4 grid x 8 unsigned orientation bins = 128 dims
  const cells = 4;
  const bins = 8;
  const cellSize = Math.floor(size / cells);
  const hog = new Float32Array(cells * cells * bins);
  let edgeEnergy = 0;

  for (let y = 1; y < size - 1; y++) {
    const cy = Math.min(cells - 1, Math.floor(y / cellSize));
    for (let x = 1; x < size - 1; x++) {
      const cx = Math.min(cells - 1, Math.floor(x / cellSize));
      const gx = normPatch[y * size + x + 1] - normPatch[y * size + x - 1];
      const gy = normPatch[(y + 1) * size + x] - normPatch[(y - 1) * size + x];
      const mag = Math.sqrt(gx * gx + gy * gy);
      edgeEnergy += mag;

      let angle = Math.atan2(gy, gx);
      if (angle < 0) angle += Math.PI; // unsigned [0, PI)
      const binPos = (angle / Math.PI) * bins;
      const b0 = Math.floor(binPos) % bins;
      const b1 = (b0 + 1) % bins;
      const frac = binPos - Math.floor(binPos);

      const offset = (cy * cells + cx) * bins;
      hog[offset + b0] += mag * (1 - frac);
      hog[offset + b1] += mag * frac;
    }
  }

  // Center HOG bins per cell so unrelated faces produce stronger angular separation
  for (let c = 0; c < cells * cells; c++) {
    const offset = c * bins;
    let cMean = 0;
    for (let b = 0; b < bins; b++) cMean += hog[offset + b];
    cMean /= bins;
    let cNorm = 0;
    for (let b = 0; b < bins; b++) {
      const v = hog[offset + b] - cMean;
      hog[offset + b] = v;
      cNorm += v * v;
    }
    const denom = Math.sqrt(cNorm) + 1e-6;
    for (let b = 0; b < bins; b++) {
      hog[offset + b] /= denom;
    }
  }

  // 2. 2D low-frequency DCT (8x8 minus DC = 63 dims), emphasizing discriminative facial harmonics
  const dctRaw = patchDct2D(normPatch, size, 8);
  let dctMean = 0;
  for (let i = 0; i < dctRaw.length; i++) dctMean += dctRaw[i];
  dctMean /= Math.max(1, dctRaw.length);
  const dctCentered = dctRaw.map((v, i) => {
    // Slightly de-emphasize very coarse top-left silhouette modes (background/hair outline)
    const weight = i < 3 ? 0.55 : 1.1;
    return (v - dctMean) * weight;
  });
  const dct = l2Normalize(dctCentered);

  // 3. 4x4 regional contrast & luminance profile (16 dims), mean-centered & L2-normalized
  const regional = new Float32Array(16);
  let symDiff = 0;
  let regMean = 0;
  for (let ry = 0; ry < 4; ry++) {
    for (let rx = 0; rx < 4; rx++) {
      let s = 0;
      let count = 0;
      const y0 = ry * cellSize;
      const x0 = rx * cellSize;
      for (let y = y0; y < y0 + cellSize && y < size; y++) {
        for (let x = x0; x < x0 + cellSize && x < size; x++) {
          s += normPatch[y * size + x];
          count++;
        }
      }
      const val = count > 0 ? s / count : 0;
      regional[ry * 4 + rx] = val;
      regMean += val;
    }
  }
  regMean /= 16;
  for (let i = 0; i < 16; i++) regional[i] -= regMean;
  const regionalNorm = l2Normalize(regional);

  // Left-right bilateral symmetry cue for framing/liveness quality hint
  for (let y = 0; y < size; y += 2) {
    for (let x = 0; x < size / 2; x += 2) {
      symDiff += Math.abs(normPatch[y * size + x] - normPatch[y * size + (size - 1 - x)]);
    }
  }
  const avgSymDiff = symDiff / ((size / 2) * (size / 4));
  const symmetryScore = Math.max(0, Math.min(1, 1 - avgSymDiff * 0.42));

  // Weighted concatenation -> L2-normalized 207-dim embedding
  const combined = new Float32Array(FACE_EMBEDDING_DIM);
  let cursor = 0;
  for (let i = 0; i < hog.length; i++) combined[cursor++] = hog[i] * 0.34;
  for (let i = 0; i < dct.length; i++) combined[cursor++] = dct[i] * 1.25;
  for (let i = 0; i < regionalNorm.length; i++) combined[cursor++] = regionalNorm[i] * 0.9;

  const avgEdge = edgeEnergy / ((size - 2) * (size - 2));
  const exposureScore = 1 - Math.min(1, Math.abs(meanL - 128) / 110);
  const contrastScore = Math.min(1, stdL / 58);
  const sharpnessScore = Math.min(1, avgEdge / 0.9);
  const quality = Math.max(
    0.2,
    Math.min(0.99, exposureScore * 0.25 + contrastScore * 0.35 + sharpnessScore * 0.25 + symmetryScore * 0.15),
  );

  const livenessHint = Math.max(0.25, Math.min(0.98, sharpnessScore * 0.45 + symmetryScore * 0.3 + contrastScore * 0.25));

  return {
    embedding: l2Normalize(combined),
    quality,
    livenessHint,
  };
}

interface NativeFaceDetection {
  boundingBox: DOMRectReadOnly;
}

interface NativeFaceDetectorCtor {
  new (options?: { fastMode?: boolean; maxDetectedFaces?: number }): {
    detect: (source: ImageBitmapSource) => Promise<NativeFaceDetection[]>;
  };
}

/**
 * Extract a face embedding from an HTMLImageElement, HTMLVideoElement, or HTMLCanvasElement.
 * Uses browser-native FaceDetector when available, otherwise our local YCbCr detector.
 */
export async function extractFaceEmbeddingFromSource(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
): Promise<FaceExtractionOutput> {
  const start = performance.now();

  const srcWidth =
    source instanceof HTMLVideoElement
      ? source.videoWidth
      : source instanceof HTMLImageElement
        ? source.naturalWidth || source.width
        : source.width;
  const srcHeight =
    source instanceof HTMLVideoElement
      ? source.videoHeight
      : source instanceof HTMLImageElement
        ? source.naturalHeight || source.height
        : source.height;

  const safeW = Math.max(1, srcWidth);
  const safeH = Math.max(1, srcHeight);

  // Downsample to max 224px for fast local detection
  const scale = Math.min(1, 224 / Math.max(safeW, safeH));
  const dw = Math.max(16, Math.round(safeW * scale));
  const dh = Math.max(16, Math.round(safeH * scale));

  const workCanvas = document.createElement('canvas');
  workCanvas.width = dw;
  workCanvas.height = dh;
  const wCtx = workCanvas.getContext('2d', { willReadFrequently: true });
  if (!wCtx) {
    throw new Error('Unable to initialize local 2D canvas context.');
  }
  wCtx.drawImage(source, 0, 0, dw, dh);

  let detector: 'native' | 'local-ycbcr' = 'local-ycbcr';
  let box: BoundingBox | null = null;

  const maybeCtor = (window as unknown as { FaceDetector?: NativeFaceDetectorCtor }).FaceDetector;
  if (maybeCtor) {
    try {
      const native = new maybeCtor({ fastMode: true, maxDetectedFaces: 1 });
      const faces = await native.detect(workCanvas);
      if (faces.length > 0) {
        const bb = faces[0].boundingBox;
        box = {
          x: Math.max(0, Math.min(0.95, bb.x / dw)),
          y: Math.max(0, Math.min(0.95, bb.y / dh)),
          width: Math.max(0.12, Math.min(1, bb.width / dw)),
          height: Math.max(0.12, Math.min(1, bb.height / dh)),
          confidence: 0.96,
        };
        detector = 'native';
      }
    } catch {
      // Fallback transparently to local YCbCr detector
    }
  }

  if (!box) {
    const imgData = wCtx.getImageData(0, 0, dw, dh);
    box = detectFaceBoxFromRgba(imgData.data, dw, dh);
  }

  // Crop aligned 64x64 face patch
  const patchCanvas = document.createElement('canvas');
  patchCanvas.width = FACE_PATCH_SIZE;
  patchCanvas.height = FACE_PATCH_SIZE;
  const pCtx = patchCanvas.getContext('2d', { willReadFrequently: true });
  if (!pCtx) {
    throw new Error('Unable to initialize patch canvas context.');
  }

  pCtx.drawImage(
    source,
    box.x * safeW,
    box.y * safeH,
    box.width * safeW,
    box.height * safeH,
    0,
    0,
    FACE_PATCH_SIZE,
    FACE_PATCH_SIZE,
  );

  const patchData = pCtx.getImageData(0, 0, FACE_PATCH_SIZE, FACE_PATCH_SIZE).data;
  const { embedding, quality, livenessHint } = extractFaceDescriptorFromPatch(
    patchData,
    FACE_PATCH_SIZE,
  );

  const latencyMs = Math.max(0.2, performance.now() - start);

  return {
    embedding,
    box,
    quality,
    latencyMs,
    detector,
    livenessHint,
  };
}

export interface MultiFaceExtractionOutput {
  faces: FaceExtractionOutput[];
  detector: 'native' | 'local-ycbcr';
  totalLatencyMs: number;
  sourceWidth: number;
  sourceHeight: number;
}

/**
 * Detect and extract embeddings for all visible faces (up to maxFaces) in a frame.
 * Reuses native FaceDetector when available, otherwise our connected-component YCbCr detector.
 */
export async function extractAllFacesFromSource(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  maxFaces = 4,
): Promise<MultiFaceExtractionOutput> {
  const start = performance.now();

  const srcWidth =
    source instanceof HTMLVideoElement
      ? source.videoWidth
      : source instanceof HTMLImageElement
        ? source.naturalWidth || source.width
        : source.width;
  const srcHeight =
    source instanceof HTMLVideoElement
      ? source.videoHeight
      : source instanceof HTMLImageElement
        ? source.naturalHeight || source.height
        : source.height;

  const safeW = Math.max(1, srcWidth);
  const safeH = Math.max(1, srcHeight);

  const scale = Math.min(1, 224 / Math.max(safeW, safeH));
  const dw = Math.max(16, Math.round(safeW * scale));
  const dh = Math.max(16, Math.round(safeH * scale));

  const workCanvas = document.createElement('canvas');
  workCanvas.width = dw;
  workCanvas.height = dh;
  const wCtx = workCanvas.getContext('2d', { willReadFrequently: true });
  if (!wCtx) {
    throw new Error('Unable to initialize local 2D canvas context.');
  }
  wCtx.drawImage(source, 0, 0, dw, dh);

  let detector: 'native' | 'local-ycbcr' = 'local-ycbcr';
  let boxes: BoundingBox[] = [];

  const maybeCtor = (window as unknown as { FaceDetector?: NativeFaceDetectorCtor }).FaceDetector;
  if (maybeCtor) {
    try {
      const native = new maybeCtor({ fastMode: true, maxDetectedFaces: maxFaces });
      const detected = await native.detect(workCanvas);
      if (detected.length > 0) {
        boxes = detected.slice(0, maxFaces).map((d) => {
          const bb = d.boundingBox;
          return {
            x: Math.max(0, Math.min(0.95, bb.x / dw)),
            y: Math.max(0, Math.min(0.95, bb.y / dh)),
            width: Math.max(0.08, Math.min(1, bb.width / dw)),
            height: Math.max(0.08, Math.min(1, bb.height / dh)),
            confidence: 0.96,
          };
        });
        detector = 'native';
      }
    } catch {
      // Fallback transparently to local YCbCr detector
    }
  }

  if (boxes.length === 0) {
    const imgData = wCtx.getImageData(0, 0, dw, dh);
    boxes = detectMultipleFaceBoxesFromRgba(imgData.data, dw, dh, maxFaces);
  }

  const patchCanvas = document.createElement('canvas');
  patchCanvas.width = FACE_PATCH_SIZE;
  patchCanvas.height = FACE_PATCH_SIZE;
  const pCtx = patchCanvas.getContext('2d', { willReadFrequently: true });
  if (!pCtx) {
    throw new Error('Unable to initialize patch canvas context.');
  }

  const faces: FaceExtractionOutput[] = [];
  for (const box of boxes) {
    pCtx.clearRect(0, 0, FACE_PATCH_SIZE, FACE_PATCH_SIZE);
    pCtx.drawImage(
      source,
      box.x * safeW,
      box.y * safeH,
      box.width * safeW,
      box.height * safeH,
      0,
      0,
      FACE_PATCH_SIZE,
      FACE_PATCH_SIZE,
    );
    const patchData = pCtx.getImageData(0, 0, FACE_PATCH_SIZE, FACE_PATCH_SIZE).data;
    const { embedding, quality, livenessHint } = extractFaceDescriptorFromPatch(
      patchData,
      FACE_PATCH_SIZE,
    );
    faces.push({
      embedding,
      box,
      quality,
      latencyMs: Math.max(0.2, (performance.now() - start) / Math.max(1, boxes.length)),
      detector,
      livenessHint,
    });
  }

  return {
    faces,
    detector,
    totalLatencyMs: Math.max(0.2, performance.now() - start),
    sourceWidth: safeW,
    sourceHeight: safeH,
  };
}

export async function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load local image: ${src}`));
    img.src = src;
  });
}

export function createThumbnailDataUrl(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  size = 160,
): string {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  const sw =
    source instanceof HTMLVideoElement
      ? source.videoWidth
      : source instanceof HTMLImageElement
        ? source.naturalWidth || source.width
        : source.width;
  const sh =
    source instanceof HTMLVideoElement
      ? source.videoHeight
      : source instanceof HTMLImageElement
        ? source.naturalHeight || source.height
        : source.height;
  const side = Math.min(sw, sh);
  const sx = (sw - side) / 2;
  const sy = (sh - side) / 2;
  ctx.drawImage(source, sx, sy, side, side, 0, 0, size, size);
  return canvas.toDataURL('image/jpeg', 0.82);
}
