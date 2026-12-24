import type { BoundingBox } from '../types/biometric';
import { averageEmbeddings } from './math';

export interface FaceLandmarkPoint {
  x: number;
  y: number;
}

export interface FacePoseInfo {
  yawDeg: number;   // negative = turned left, positive = turned right
  pitchDeg: number; // negative = looking up, positive = looking down
  rollDeg: number;  // tilt angle of eye line
  ear: number;      // average eye aspect ratio (~0.25-0.35 open, <0.18 blink)
  guidance: string; // concise actionable hint
  poseQuality: number; // [0..1] suitability for enrollment/matching
}

export interface TrackedFaceState {
  id: number;
  box: BoundingBox;
  smoothedEmbedding: number[];
  embeddingHistory: number[][];
  landmarks: FaceLandmarkPoint[];
  expression: string | null;
  pose: FacePoseInfo | null;
  seenFrames: number;
  missedFrames: number;
  lastTimestamp: number;
}

export function computeBoxIoU(a: BoundingBox, b: BoundingBox): number {
  const ax2 = a.x + a.width;
  const ay2 = a.y + a.height;
  const bx2 = b.x + b.width;
  const by2 = b.y + b.height;

  const ix1 = Math.max(a.x, b.x);
  const iy1 = Math.max(a.y, b.y);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);

  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;

  const areaA = Math.max(1e-6, a.width * a.height);
  const areaB = Math.max(1e-6, b.width * b.height);
  return inter / (areaA + areaB - inter);
}

function eyeAspectRatio(pts: FaceLandmarkPoint[]): number {
  if (pts.length < 6) return 0.3;
  const dist = (i: number, j: number) =>
    Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y);
  const v1 = dist(1, 5);
  const v2 = dist(2, 4);
  const h = Math.max(1e-4, dist(0, 3));
  return (v1 + v2) / (2 * h);
}

/**
 * Computes head yaw/pitch/roll, eye aspect ratio, and framing guidance
 * from 68 normalized facial landmarks (0..1 image coordinates).
 */
export function analyzeFacePoseAndGuidance(
  landmarks: FaceLandmarkPoint[],
  box: BoundingBox,
  brightness = 128,
): FacePoseInfo {
  const fallback: FacePoseInfo = {
    yawDeg: 0,
    pitchDeg: 0,
    rollDeg: 0,
    ear: 0.28,
    guidance: box.width < 0.16 ? 'move closer' : 'ready',
    poseQuality: box.width < 0.16 ? 0.5 : 0.78,
  };

  if (landmarks.length < 68) return fallback;

  // Standard 68-point iBUG landmark indices
  const leftEyePts = landmarks.slice(36, 42);
  const rightEyePts = landmarks.slice(42, 48);
  const noseTip = landmarks[30];
  const chin = landmarks[8];
  const jawLeft = landmarks[0];
  const jawRight = landmarks[16];

  const avgPt = (pts: FaceLandmarkPoint[]) => ({
    x: pts.reduce((s, p) => s + p.x, 0) / pts.length,
    y: pts.reduce((s, p) => s + p.y, 0) / pts.length,
  });

  const leftEye = avgPt(leftEyePts);
  const rightEye = avgPt(rightEyePts);
  const eyeMid = { x: (leftEye.x + rightEye.x) / 2, y: (leftEye.y + rightEye.y) / 2 };

  // Roll angle (degrees) from eye line
  const rollDeg = Math.round(
    (Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x) * 180) / Math.PI,
  );

  // Yaw estimate from nose offset relative to jaw symmetry
  const distLeft = Math.max(1e-4, noseTip.x - jawLeft.x);
  const distRight = Math.max(1e-4, jawRight.x - noseTip.x);
  const yawRatio = (distLeft - distRight) / (distLeft + distRight);
  const yawDeg = Math.round(Math.max(-55, Math.min(55, yawRatio * 72)));

  // Pitch estimate from nose-to-eye vs nose-to-chin vertical proportion
  const eyeToNose = Math.max(1e-4, noseTip.y - eyeMid.y);
  const noseToChin = Math.max(1e-4, chin.y - noseTip.y);
  const pitchRatio = eyeToNose / (eyeToNose + noseToChin) - 0.36;
  const pitchDeg = Math.round(Math.max(-45, Math.min(45, pitchRatio * 140)));

  const ear = Number(((eyeAspectRatio(leftEyePts) + eyeAspectRatio(rightEyePts)) / 2).toFixed(2));

  let guidance = 'ready';
  if (brightness < 48) {
    guidance = 'more light';
  } else if (box.width < 0.14 || box.height < 0.16) {
    guidance = 'move closer';
  } else if (Math.abs(yawDeg) > 22) {
    guidance = 'turn straight';
  } else if (Math.abs(rollDeg) > 18) {
    guidance = 'level head';
  } else if (Math.abs(pitchDeg) > 22) {
    guidance = 'look at camera';
  } else if (ear < 0.15) {
    guidance = 'eyes closed';
  }

  const posePenalty =
    Math.min(0.45, (Math.abs(yawDeg) / 55) * 0.35 + (Math.abs(rollDeg) / 40) * 0.2 + (Math.abs(pitchDeg) / 45) * 0.2);
  const sizeScore = Math.min(1, box.width / 0.24);
  const lightScore = brightness < 42 ? 0.45 : brightness > 225 ? 0.7 : 1;
  const poseQuality = Number(
    Math.max(0.25, Math.min(0.99, (1 - posePenalty) * 0.55 + sizeScore * 0.3 + lightScore * 0.15)).toFixed(2),
  );

  return { yawDeg, pitchDeg, rollDeg, ear, guidance, poseQuality };
}

export interface RawTrackedDetection {
  box: BoundingBox;
  embedding: number[];
  landmarks: FaceLandmarkPoint[];
  expression: string | null;
  pose: FacePoseInfo | null;
}

/**
 * Multi-frame IoU face tracker with EMA bounding-box smoothing and
 * rolling embedding averaging to eliminate live bounding-box jitter and label flicker.
 */
export class MultiFaceTracker {
  private tracks: TrackedFaceState[] = [];
  private nextId = 1;
  private readonly maxHistory: number;
  private readonly boxAlpha: number;
  private readonly maxMissed: number;

  constructor(options?: { maxHistory?: number; boxAlpha?: number; maxMissed?: number }) {
    this.maxHistory = options?.maxHistory ?? 5;
    this.boxAlpha = options?.boxAlpha ?? 0.45;
    this.maxMissed = options?.maxMissed ?? 3;
  }

  reset(): void {
    this.tracks = [];
    this.nextId = 1;
  }

  update(detections: RawTrackedDetection[], now = Date.now()): TrackedFaceState[] {
    const usedTrackIndices = new Set<number>();
    const updatedTracks: TrackedFaceState[] = [];

    for (const det of detections) {
      let bestIdx = -1;
      let bestIoU = 0.28; // Minimum overlap to stay locked to same face ID

      for (let i = 0; i < this.tracks.length; i++) {
        if (usedTrackIndices.has(i)) continue;
        const iou = computeBoxIoU(this.tracks[i].box, det.box);
        if (iou > bestIoU) {
          bestIoU = iou;
          bestIdx = i;
        }
      }

      if (bestIdx >= 0) {
        usedTrackIndices.add(bestIdx);
        const prev = this.tracks[bestIdx];
        const a = this.boxAlpha;
        const smoothedBox: BoundingBox = {
          x: prev.box.x + (det.box.x - prev.box.x) * a,
          y: prev.box.y + (det.box.y - prev.box.y) * a,
          width: prev.box.width + (det.box.width - prev.box.width) * a,
          height: prev.box.height + (det.box.height - prev.box.height) * a,
          confidence: det.box.confidence,
        };

        // Keep embedding history only if dimensions match
        const sameDim =
          prev.embeddingHistory.length > 0 &&
          prev.embeddingHistory[0].length === det.embedding.length;
        const history = sameDim
          ? [...prev.embeddingHistory, det.embedding].slice(-this.maxHistory)
          : [det.embedding];
        const smoothedEmbedding = averageEmbeddings(history);

        updatedTracks.push({
          id: prev.id,
          box: smoothedBox,
          smoothedEmbedding: smoothedEmbedding.length > 0 ? smoothedEmbedding : det.embedding,
          embeddingHistory: history,
          landmarks: det.landmarks,
          expression: det.expression,
          pose: det.pose,
          seenFrames: prev.seenFrames + 1,
          missedFrames: 0,
          lastTimestamp: now,
        });
      } else {
        updatedTracks.push({
          id: this.nextId++,
          box: det.box,
          smoothedEmbedding: det.embedding,
          embeddingHistory: [det.embedding],
          landmarks: det.landmarks,
          expression: det.expression,
          pose: det.pose,
          seenFrames: 1,
          missedFrames: 0,
          lastTimestamp: now,
        });
      }
    }

    // Briefly retain tracks for up to maxMissed frames to survive blinks/brief occlusion
    for (let i = 0; i < this.tracks.length; i++) {
      if (usedTrackIndices.has(i)) continue;
      const prev = this.tracks[i];
      if (prev.missedFrames + 1 <= this.maxMissed) {
        updatedTracks.push({
          ...prev,
          missedFrames: prev.missedFrames + 1,
        });
      }
    }

    this.tracks = updatedTracks;
    // Return active tracks sorted left-to-right for stable visual ordering
    return [...updatedTracks]
      .filter((t) => t.missedFrames === 0)
      .sort((a, b) => a.box.x - b.box.x);
  }
}

/**
 * Calibrated Euclidean L2 distance -> [0..1] similarity score for 128-dim
 * neural face recognition embeddings (ResNet-34 / triplet loss).
 */
export function faceDistanceToScore(distance: number): number {
  const d = Math.max(0, distance);
  const score = 1 / (1 + Math.exp((d - 0.56) * 10.5));
  return Math.max(0, Math.min(1, score));
}

/**
 * Euclidean L2 distance between two equal-length embeddings.
 */
export function euclideanDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length || a.length === 0) return 999;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    sum += diff * diff;
  }
  return Math.sqrt(sum);
}
