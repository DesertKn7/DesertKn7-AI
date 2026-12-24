import type {
  BiometricProfile,
  CandidateScore,
  DecisionStatus,
  Modality,
  PrivacySettings,
  RecognitionResult,
} from '../types/biometric';
import { euclideanDistance, faceDistanceToScore } from './faceTracker';
import { cosineSimilarity } from './math';

export interface EvaluateMatchInput {
  modality: Modality;
  faceEmbedding: number[] | null;
  voiceEmbedding: number[] | null;
  profiles: BiometricProfile[];
  settings: PrivacySettings;
  faceLatencyMs?: number | null;
  voiceLatencyMs?: number | null;
  quality?: number;
  sourceLabel?: string;
}

export function getActiveThreshold(modality: Modality, settings: PrivacySettings): number {
  if (modality === 'face') return settings.faceThreshold;
  if (modality === 'voice') return settings.voiceThreshold;
  return settings.dualThreshold;
}

export function evaluateMatch(input: EvaluateMatchInput): RecognitionResult {
  const {
    modality,
    faceEmbedding,
    voiceEmbedding,
    profiles,
    settings,
    faceLatencyMs = null,
    voiceLatencyMs = null,
    quality = 0.85,
    sourceLabel = 'Local sensor',
  } = input;

  const threshold = getActiveThreshold(modality, settings);
  const totalLatencyMs = Number(((faceLatencyMs ?? 0) + (voiceLatencyMs ?? 0)).toFixed(2));
  const id = `rec_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

  const scoreFace = (query: number[], enrolled: number[]): number | null => {
    if (query.length !== enrolled.length || query.length === 0) return null;
    // 128-dim embeddings come from ResNet-34 trained with triplet Euclidean loss
    if (query.length === 128) {
      return faceDistanceToScore(euclideanDistance(query, enrolled));
    }
    return Math.max(0, cosineSimilarity(query, enrolled));
  };

  // Filter profiles eligible for the active modality and matching embedding dimensions
  const eligible = profiles.filter((p) => {
    const faceCompat = Boolean(
      faceEmbedding && p.faceEmbedding && faceEmbedding.length === p.faceEmbedding.length,
    );
    const voiceCompat = Boolean(
      voiceEmbedding && p.voiceEmbedding && voiceEmbedding.length === p.voiceEmbedding.length,
    );
    if (modality === 'face') return faceCompat;
    if (modality === 'voice') return voiceCompat;
    return faceCompat || voiceCompat;
  });

  if (eligible.length === 0) {
    return {
      id,
      timestamp: Date.now(),
      modality,
      status: 'no_profiles',
      matchedProfileId: null,
      matchedName: null,
      matchedRole: null,
      score: 0,
      margin: 0,
      faceScore: null,
      voiceScore: null,
      thresholdUsed: threshold,
      faceLatencyMs,
      voiceLatencyMs,
      totalLatencyMs,
      quality,
      candidates: [],
      sourceLabel,
    };
  }

  const faceWeight = Math.max(0.1, Math.min(0.9, settings.faceWeight));
  const voiceWeight = 1 - faceWeight;

  const candidates: CandidateScore[] = eligible.map((profile) => {
    const faceScore =
      faceEmbedding && profile.faceEmbedding
        ? scoreFace(faceEmbedding, profile.faceEmbedding)
        : null;
    const voiceScore =
      voiceEmbedding && profile.voiceEmbedding && voiceEmbedding.length === profile.voiceEmbedding.length
        ? Math.max(0, cosineSimilarity(voiceEmbedding, profile.voiceEmbedding))
        : null;

    let combined = 0;
    if (modality === 'face') {
      combined = faceScore ?? 0;
    } else if (modality === 'voice') {
      combined = voiceScore ?? 0;
    } else {
      if (faceScore !== null && voiceScore !== null) {
        combined = faceScore * faceWeight + voiceScore * voiceWeight;
      } else if (faceScore !== null) {
        combined = faceScore;
      } else if (voiceScore !== null) {
        combined = voiceScore;
      }
    }

    return {
      profileId: profile.id,
      name: profile.name,
      role: profile.role,
      score: Number(combined.toFixed(4)),
      faceScore: faceScore !== null ? Number(faceScore.toFixed(4)) : null,
      voiceScore: voiceScore !== null ? Number(voiceScore.toFixed(4)) : null,
      avatarDataUrl: profile.avatarDataUrl,
    };
  });

  candidates.sort((a, b) => b.score - a.score);

  const top = candidates[0];
  const second = candidates[1];
  const margin = Number((top.score - (second ? second.score : 0)).toFixed(4));

  let status: DecisionStatus = 'unknown';
  if (top.score >= threshold) {
    status = 'verified';
  } else if (top.score >= threshold - settings.uncertainBand) {
    status = 'uncertain';
  }

  return {
    id,
    timestamp: Date.now(),
    modality,
    status,
    matchedProfileId: status === 'unknown' ? null : top.profileId,
    matchedName: status === 'unknown' ? null : top.name,
    matchedRole: status === 'unknown' ? null : top.role,
    score: top.score,
    margin,
    faceScore: top.faceScore,
    voiceScore: top.voiceScore,
    thresholdUsed: threshold,
    faceLatencyMs,
    voiceLatencyMs,
    totalLatencyMs,
    quality,
    candidates: candidates.slice(0, 5),
    sourceLabel,
  };
}

export function formatScorePercent(score: number | null): string {
  if (score === null || Number.isNaN(score)) return '—';
  return `${(score * 100).toFixed(1)}%`;
}

export function formatLatency(ms: number | null): string {
  if (ms === null || Number.isNaN(ms)) return '—';
  return `${ms.toFixed(1)} ms`;
}

export function decisionLabel(status: DecisionStatus): string {
  switch (status) {
    case 'verified':
      return 'Verified';
    case 'uncertain':
      return 'Needs Review';
    case 'unknown':
      return 'Unrecognized';
    case 'no_profiles':
      return 'No Enrolled Profiles';
    default:
      return 'Ready';
  }
}

export function csvEscape(value: string | number | null): string {
  const str = value === null ? '' : String(value);
  if (/[",\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function historyToCsv(entries: RecognitionResult[]): string {
  const header = [
    'Timestamp',
    'Modality',
    'Status',
    'Matched Name',
    'Score (%)',
    'Face (%)',
    'Voice (%)',
    'Threshold (%)',
    'Latency (ms)',
    'Source',
  ].join(',');

  const rows = entries.map((e) =>
    [
      new Date(e.timestamp).toISOString(),
      e.modality,
      decisionLabel(e.status),
      e.matchedName ?? 'Unknown',
      (e.score * 100).toFixed(1),
      e.faceScore !== null ? (e.faceScore * 100).toFixed(1) : '',
      e.voiceScore !== null ? (e.voiceScore * 100).toFixed(1) : '',
      (e.thresholdUsed * 100).toFixed(1),
      e.totalLatencyMs.toFixed(1),
      e.sourceLabel,
    ]
      .map(csvEscape)
      .join(','),
  );

  return [header, ...rows].join('\n');
}
