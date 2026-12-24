import test from 'node:test';
import assert from 'node:assert/strict';
import {
  cosineSimilarity,
  l2Normalize,
  updateCentroid,
  fft,
} from './math';
import {
  computeBoxIoU,
  euclideanDistance,
  faceDistanceToScore,
  MultiFaceTracker,
  analyzeFacePoseAndGuidance,
} from './faceTracker';
import {
  computeSquareCoverRect,
  detectFaceBoxFromRgba,
  detectMultipleFaceBoxesFromRgba,
  extractFaceDescriptorFromPatch,
  FACE_PATCH_SIZE,
  FACE_EMBEDDING_DIM,
} from './faceEngine';
import {
  extractVoiceEmbeddingFromPcm,
  synthesizeSpeakerPcm,
  VOICE_EMBEDDING_DIM,
} from './voiceEngine';
import {
  evaluateMatch,
  historyToCsv,
  decisionLabel,
} from './biometricEngine';
import { DEFAULT_PRIVACY_SETTINGS, type BiometricProfile } from '../types/biometric';

test('l2Normalize produces unit vector and handles zero vector', () => {
  const unit = l2Normalize([3, 4]);
  assert.ok(Math.abs(unit[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(unit[1] - 0.8) < 1e-6);
  assert.deepEqual(l2Normalize([0, 0, 0]), [0, 0, 0]);
});

test('cosineSimilarity discriminates identical, orthogonal, and opposite vectors', () => {
  assert.ok(Math.abs(cosineSimilarity([1, 2, 3], [2, 4, 6]) - 1) < 1e-6);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-6);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-6);
});

test('updateCentroid shifts average toward newly enrolled sample', () => {
  const initial = l2Normalize([1, 0]);
  const updated = updateCentroid(initial, 1, l2Normalize([0, 1]));
  assert.ok(Math.abs(updated[0] - updated[1]) < 1e-6);
});

test('fft preserves Parseval energy on impulse signal', () => {
  const real = new Float32Array([1, 0, 0, 0, 0, 0, 0, 0]);
  const imag = new Float32Array(8);
  fft(real, imag);
  for (let i = 0; i < 8; i++) {
    assert.ok(Math.abs(real[i] - 1) < 1e-6);
    assert.ok(Math.abs(imag[i]) < 1e-6);
  }
});

test('voice engine separates distinct synthesized speakers reliably', () => {
  const speakerA1 = synthesizeSpeakerPcm({
    f0Hz: 118,
    formants: [520, 1450, 2450],
    seed: 101,
  });
  const speakerA2 = synthesizeSpeakerPcm({
    f0Hz: 120,
    formants: [525, 1470, 2470],
    seed: 202,
  });
  const speakerB = synthesizeSpeakerPcm({
    f0Hz: 235,
    formants: [780, 2250, 3150],
    seed: 303,
  });

  const embA1 = extractVoiceEmbeddingFromPcm(speakerA1);
  const embA2 = extractVoiceEmbeddingFromPcm(speakerA2);
  const embB = extractVoiceEmbeddingFromPcm(speakerB);

  assert.equal(embA1.embedding.length, VOICE_EMBEDDING_DIM);
  assert.ok(embA1.pitchHz > 90 && embA1.pitchHz < 160);
  assert.ok(embB.pitchHz > 190 && embB.pitchHz < 280);

  const sameSpeakerSim = cosineSimilarity(embA1.embedding, embA2.embedding);
  const diffSpeakerSim = cosineSimilarity(embA1.embedding, embB.embedding);
  assert.ok(sameSpeakerSim > diffSpeakerSim + 0.25, `Expected same (${sameSpeakerSim}) >> diff (${diffSpeakerSim})`);
});

test('face descriptor produces normalized 207-dim vector and separates distinct patterns', () => {
  const makePatch = (mode: 'vertical' | 'horizontal') => {
    const data = new Uint8ClampedArray(FACE_PATCH_SIZE * FACE_PATCH_SIZE * 4);
    for (let y = 0; y < FACE_PATCH_SIZE; y++) {
      for (let x = 0; x < FACE_PATCH_SIZE; x++) {
        const val = mode === 'vertical'
          ? Math.round(90 + 100 * Math.sin((x / FACE_PATCH_SIZE) * Math.PI * 3))
          : Math.round(90 + 100 * Math.sin((y / FACE_PATCH_SIZE) * Math.PI * 3));
        const idx = (y * FACE_PATCH_SIZE + x) * 4;
        data[idx] = val;
        data[idx + 1] = val;
        data[idx + 2] = val;
        data[idx + 3] = 255;
      }
    }
    return data;
  };

  const v1 = extractFaceDescriptorFromPatch(makePatch('vertical'));
  const h1 = extractFaceDescriptorFromPatch(makePatch('horizontal'));
  assert.equal(v1.embedding.length, FACE_EMBEDDING_DIM);
  const simSame = cosineSimilarity(v1.embedding, v1.embedding);
  const simDiff = cosineSimilarity(v1.embedding, h1.embedding);
  assert.ok(simSame > 0.99);
  assert.ok(simDiff < 0.5, `Expected low cross-similarity, got ${simDiff}`);
});

test('detectFaceBoxFromRgba locates centered skin-tone region', () => {
  const w = 64;
  const h = 64;
  const rgba = new Uint8ClampedArray(w * h * 4);
  // Neutral cool background
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4] = 210;
    rgba[i * 4 + 1] = 216;
    rgba[i * 4 + 2] = 222;
    rgba[i * 4 + 3] = 255;
  }
  // Skin-tone face oval in upper-middle
  for (let y = 16; y < 44; y++) {
    for (let x = 22; x < 42; x++) {
      const idx = (y * w + x) * 4;
      rgba[idx] = 198;
      rgba[idx + 1] = 148;
      rgba[idx + 2] = 122;
    }
  }
  const box = detectFaceBoxFromRgba(rgba, w, h);
  assert.ok(box.x > 0.1 && box.x < 0.45);
  assert.ok(box.y > 0.08 && box.y < 0.4);
  assert.ok(box.confidence > 0.5);
});

test('evaluateMatch fuses face and voice scores and classifies decision bands', () => {
  const profiles: BiometricProfile[] = [
    {
      id: 'p1',
      name: 'Maya Patel',
      role: 'Field Lead',
      createdAt: 1,
      updatedAt: 1,
      faceEmbedding: l2Normalize([1, 0, 0, 0]),
      faceSampleCount: 1,
      faceSamples: [],
      voiceEmbedding: l2Normalize([1, 0, 0, 0]),
      voiceSampleCount: 1,
      voiceSamples: [],
    },
    {
      id: 'p2',
      name: 'Daniel Weber',
      role: 'Systems Engineer',
      createdAt: 1,
      updatedAt: 1,
      faceEmbedding: l2Normalize([0, 1, 0, 0]),
      faceSampleCount: 1,
      faceSamples: [],
      voiceEmbedding: l2Normalize([0, 1, 0, 0]),
      voiceSampleCount: 1,
      voiceSamples: [],
    },
  ];

  const verified = evaluateMatch({
    modality: 'dual',
    faceEmbedding: l2Normalize([0.96, 0.12, 0, 0]),
    voiceEmbedding: l2Normalize([0.95, 0.15, 0, 0]),
    profiles,
    settings: DEFAULT_PRIVACY_SETTINGS,
    faceLatencyMs: 3.2,
    voiceLatencyMs: 6.4,
  });
  assert.equal(verified.status, 'verified');
  assert.equal(verified.matchedProfileId, 'p1');
  assert.ok(Math.abs(verified.totalLatencyMs - 9.6) < 0.05);

  const unknown = evaluateMatch({
    modality: 'face',
    faceEmbedding: l2Normalize([0, 0, 1, 0]),
    voiceEmbedding: null,
    profiles,
    settings: DEFAULT_PRIVACY_SETTINGS,
  });
  assert.equal(unknown.status, 'unknown');
  assert.equal(unknown.matchedProfileId, null);

  const empty = evaluateMatch({
    modality: 'face',
    faceEmbedding: l2Normalize([1, 0, 0, 0]),
    voiceEmbedding: null,
    profiles: [],
    settings: DEFAULT_PRIVACY_SETTINGS,
  });
  assert.equal(empty.status, 'no_profiles');
});

test('historyToCsv safely escapes commas and produces valid rows', () => {
  const csv = historyToCsv([
    {
      id: 'r1',
      timestamp: Date.UTC(2026, 0, 1, 12, 0, 0),
      modality: 'dual',
      status: 'verified',
      matchedProfileId: 'p1',
      matchedName: 'Patel, Maya',
      matchedRole: 'Lead',
      score: 0.912,
      margin: 0.42,
      faceScore: 0.93,
      voiceScore: 0.89,
      thresholdUsed: 0.73,
      faceLatencyMs: 3.1,
      voiceLatencyMs: 5.5,
      totalLatencyMs: 8.6,
      quality: 0.9,
      candidates: [],
      sourceLabel: 'Test Sample',
    },
  ]);
  const lines = csv.split('\n');
  assert.equal(lines.length, 2);
  assert.ok(lines[1].includes('"Patel, Maya"'));
  assert.equal(decisionLabel('uncertain'), 'Needs Review');
});

test('detectMultipleFaceBoxesFromRgba locates two separate faces side-by-side', () => {
  const w = 64;
  const h = 48;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4] = 205;
    rgba[i * 4 + 1] = 212;
    rgba[i * 4 + 2] = 220;
    rgba[i * 4 + 3] = 255;
  }
  const paintOval = (x0: number, x1: number, y0: number, y1: number) => {
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const idx = (y * w + x) * 4;
        rgba[idx] = 202;
        rgba[idx + 1] = 152;
        rgba[idx + 2] = 124;
      }
    }
  };
  paintOval(8, 22, 12, 32);
  paintOval(40, 54, 12, 32);

  const boxes = detectMultipleFaceBoxesFromRgba(rgba, w, h, 4);
  assert.equal(boxes.length, 2);
  assert.ok(boxes[0].x < boxes[1].x);
  assert.ok(boxes[0].x < 0.2);
  assert.ok(boxes[1].x > 0.5);
});

test('computeSquareCoverRect maps normalized boxes with aspect crop and mirroring', () => {
  const box = { x: 0.25, y: 0.25, width: 0.2, height: 0.2, confidence: 0.9 };
  // 4:3 source (640x480) rendered with object-cover in 2:1 viewport (800x400)
  // scale = 800/640 = 1.25 -> drawW = 800, drawH = 600, offsetY = -100
  const unmirrored = computeSquareCoverRect(box, 640, 480, 800, 400, false);
  const mirrored = computeSquareCoverRect(box, 640, 480, 800, 400, true);
  assert.ok(Math.abs(unmirrored.size - 160) < 1e-3);
  // Center X unmirrored = 0.35 * 800 = 280 -> left = 200
  assert.ok(Math.abs(unmirrored.x - 200) < 1e-3);
  // Center X mirrored = 800 - 280 = 520 -> left = 440
  assert.ok(Math.abs(mirrored.x - 440) < 1e-3);
  // Center Y = -100 + 0.35 * 600 = 110 -> top = 30
  assert.ok(Math.abs(unmirrored.y - 30) < 1e-3);
});

test('faceDistanceToScore calibrates ResNet-34 128d Euclidean distances sharply', () => {
  const same = faceDistanceToScore(0.32);
  const borderline = faceDistanceToScore(0.5);
  const diff = faceDistanceToScore(0.72);
  assert.ok(same > 0.9, `Expected same > 0.9, got ${same}`);
  assert.ok(borderline > 0.6 && borderline < 0.72, `Expected borderline ~0.65, got ${borderline}`);
  assert.ok(diff < 0.25, `Expected diff < 0.25, got ${diff}`);

  const a = new Array(128).fill(0);
  a[0] = 0.2;
  const b = new Array(128).fill(0);
  b[0] = 0.5;
  assert.ok(Math.abs(euclideanDistance(a, b) - 0.3) < 1e-6);

  // evaluateMatch automatically routes 128-dim face vectors through calibrated L2 scoring
  const res = evaluateMatch({
    modality: 'face',
    faceEmbedding: a,
    voiceEmbedding: null,
    profiles: [
      {
        id: 'nn1',
        name: 'User',
        role: 'owner',
        createdAt: 1,
        updatedAt: 1,
        faceEmbedding: b,
        faceSampleCount: 1,
        faceSamples: [],
        voiceEmbedding: null,
        voiceSampleCount: 0,
        voiceSamples: [],
      },
    ],
    settings: DEFAULT_PRIVACY_SETTINGS,
  });
  assert.equal(res.status, 'verified');
  assert.ok(res.score > 0.92);
});

test('MultiFaceTracker matches faces via IoU and smooths box coordinates and embeddings', () => {
  const tracker = new MultiFaceTracker({ boxAlpha: 0.5, maxHistory: 3 });
  const t1 = tracker.update([
    {
      box: { x: 0.2, y: 0.2, width: 0.2, height: 0.25, confidence: 0.9 },
      embedding: [1, 0],
      landmarks: [],
      expression: 'neutral',
      pose: null,
    },
  ]);
  assert.equal(t1.length, 1);
  const trackId = t1[0].id;

  const t2 = tracker.update([
    {
      box: { x: 0.24, y: 0.2, width: 0.2, height: 0.25, confidence: 0.92 },
      embedding: [0, 1],
      landmarks: [],
      expression: 'happy',
      pose: null,
    },
  ]);
  assert.equal(t2[0].id, trackId);
  assert.ok(Math.abs(t2[0].box.x - 0.22) < 1e-6);
  assert.equal(t2[0].seenFrames, 2);
  assert.ok(computeBoxIoU(t1[0].box, t2[0].box) > 0.6);
  // Rolling embedding averages [1,0] and [0,1] -> normalized [0.707, 0.707]
  assert.ok(Math.abs(t2[0].smoothedEmbedding[0] - t2[0].smoothedEmbedding[1]) < 1e-5);
});

test('analyzeFacePoseAndGuidance flags low light and small faces cleanly', () => {
  const far = analyzeFacePoseAndGuidance([], { x: 0.4, y: 0.4, width: 0.08, height: 0.1, confidence: 0.9 }, 140);
  assert.equal(far.guidance, 'move closer');

  const ok = analyzeFacePoseAndGuidance([], { x: 0.3, y: 0.25, width: 0.32, height: 0.4, confidence: 0.9 }, 135);
  assert.equal(ok.guidance, 'ready');
});
