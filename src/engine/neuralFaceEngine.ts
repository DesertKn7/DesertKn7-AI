import * as faceapi from '@vladmandic/face-api';
import type { BoundingBox, FaceExtractionOutput } from '../types/biometric';
import {
  analyzeFacePoseAndGuidance,
  type FaceLandmarkPoint,
  type FacePoseInfo,
} from './faceTracker';

export const NEURAL_FACE_EMBEDDING_DIM = 128;
const MODEL_URI = '/models';

export type NeuralModelStatus = 'idle' | 'loading' | 'ready' | 'error';

export interface NeuralModelSnapshot {
  status: NeuralModelStatus;
  backend: string;
  error: string | null;
}

let modelSnapshot: NeuralModelSnapshot = {
  status: 'idle',
  backend: 'cpu',
  error: null,
};

let loadPromise: Promise<boolean> | null = null;
const listeners = new Set<(snap: NeuralModelSnapshot) => void>();

function emitSnapshot(next: NeuralModelSnapshot): void {
  modelSnapshot = next;
  listeners.forEach((cb) => cb(next));
}

export function getNeuralModelSnapshot(): NeuralModelSnapshot {
  return modelSnapshot;
}

export function subscribeNeuralModel(cb: (snap: NeuralModelSnapshot) => void): () => void {
  listeners.add(cb);
  cb(modelSnapshot);
  return () => {
    listeners.delete(cb);
  };
}

/**
 * Loads offline-bundled neural face models from /public/models once per session.
 * Prefers WebGL acceleration with seamless fallback to CPU backend.
 */
export async function ensureNeuralModelsLoaded(): Promise<boolean> {
  if (modelSnapshot.status === 'ready') return true;
  if (loadPromise) return loadPromise;

  emitSnapshot({ status: 'loading', backend: 'init', error: null });

  loadPromise = (async () => {
    try {
      const tf = faceapi.tf as unknown as {
        setBackend: (name: string) => Promise<boolean>;
        getBackend: () => string;
        ready: () => Promise<void>;
        setWasmPaths?: (path: string) => void;
      };

      try {
        tf.setWasmPaths?.('/tfjs/');
        await tf.setBackend('webgl');
        await tf.ready();
      } catch {
        await tf.setBackend('cpu');
        await tf.ready();
      }

      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URI),
        faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URI),
        faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URI),
        faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URI),
      ]);

      const activeBackend = typeof tf.getBackend === 'function' ? tf.getBackend() : 'webgl';
      emitSnapshot({ status: 'ready', backend: activeBackend, error: null });
      return true;
    } catch (err) {
      const message = err instanceof Error ? err.message : 'failed to load local neural models';
      emitSnapshot({ status: 'error', backend: 'none', error: message });
      loadPromise = null;
      return false;
    }
  })();

  return loadPromise;
}

function estimateFrameBrightness(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
): number {
  try {
    const c = document.createElement('canvas');
    c.width = 24;
    c.height = 18;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return 128;
    ctx.drawImage(source, 0, 0, 24, 18);
    const data = ctx.getImageData(0, 0, 24, 18).data;
    let sum = 0;
    const px = 24 * 18;
    for (let i = 0; i < data.length; i += 4) {
      sum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    }
    return sum / px;
  } catch {
    return 128;
  }
}

export interface NeuralDetectedFace {
  output: FaceExtractionOutput;
  landmarks: FaceLandmarkPoint[];
  expression: string | null;
  pose: FacePoseInfo;
}

export interface NeuralMultiFaceResult {
  faces: NeuralDetectedFace[];
  totalLatencyMs: number;
  sourceWidth: number;
  sourceHeight: number;
  brightness: number;
}

function getSourceDimensions(source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement) {
  const w =
    source instanceof HTMLVideoElement
      ? source.videoWidth
      : source instanceof HTMLImageElement
        ? source.naturalWidth || source.width
        : source.width;
  const h =
    source instanceof HTMLVideoElement
      ? source.videoHeight
      : source instanceof HTMLImageElement
        ? source.naturalHeight || source.height
        : source.height;
  return { w: Math.max(1, w), h: Math.max(1, h) };
}

function pickTopExpression(expressions: Record<string, number> | undefined): string | null {
  if (!expressions) return null;
  let best = 'neutral';
  let bestVal = 0.25;
  for (const [k, v] of Object.entries(expressions)) {
    if (v > bestVal) {
      bestVal = v;
      best = k;
    }
  }
  return best;
}

/**
 * Detects ALL real human faces in the frame with TinyFaceDetector CNN,
 * aligns each via 68-point neural facial landmarks, extracts a 128-dim
 * ResNet-34 face recognition embedding, and estimates head pose + expression.
 */
export async function detectAndEmbedFacesNeural(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  options?: { inputSize?: 224 | 320 | 416 | 512; scoreThreshold?: number; maxFaces?: number },
): Promise<NeuralMultiFaceResult> {
  const ready = await ensureNeuralModelsLoaded();
  if (!ready) {
    throw new Error('Neural face models are unavailable.');
  }

  const start = performance.now();
  const { w: safeW, h: safeH } = getSourceDimensions(source);
  const inputSize = options?.inputSize ?? 320;
  const scoreThreshold = options?.scoreThreshold ?? 0.45;
  const maxFaces = options?.maxFaces ?? 6;

  const detectorOpts = new faceapi.TinyFaceDetectorOptions({
    inputSize,
    scoreThreshold,
  });

  const detections = await faceapi
    .detectAllFaces(source, detectorOpts)
    .withFaceLandmarks()
    .withFaceExpressions()
    .withFaceDescriptors();

  const brightness = estimateFrameBrightness(source);
  const elapsed = Math.max(1, performance.now() - start);
  const perFaceMs = elapsed / Math.max(1, detections.length);

  const faces: NeuralDetectedFace[] = detections.slice(0, maxFaces).map((det) => {
    const bb = det.detection.box;
    const normBox: BoundingBox = {
      x: Math.max(0, Math.min(0.96, bb.x / safeW)),
      y: Math.max(0, Math.min(0.96, bb.y / safeH)),
      width: Math.max(0.04, Math.min(1, bb.width / safeW)),
      height: Math.max(0.04, Math.min(1, bb.height / safeH)),
      confidence: Number(det.detection.score.toFixed(3)),
    };

    const landmarks: FaceLandmarkPoint[] = det.landmarks.positions.map((pt) => ({
      x: pt.x / safeW,
      y: pt.y / safeH,
    }));

    const pose = analyzeFacePoseAndGuidance(landmarks, normBox, brightness);
    const expression = pickTopExpression(
      det.expressions as unknown as Record<string, number>,
    );

    const embedding = Array.from(det.descriptor);
    const quality = Number(
      Math.max(0.25, Math.min(0.99, det.detection.score * 0.55 + pose.poseQuality * 0.45)).toFixed(2),
    );

    return {
      output: {
        embedding,
        box: normBox,
        quality,
        latencyMs: Number(perFaceMs.toFixed(2)),
        detector: 'native', // denotes real neural CNN+ResNet pipeline
        livenessHint: pose.poseQuality,
      },
      landmarks,
      expression,
      pose,
    };
  });

  return {
    faces,
    totalLatencyMs: Number(elapsed.toFixed(2)),
    sourceWidth: safeW,
    sourceHeight: safeH,
    brightness,
  };
}
