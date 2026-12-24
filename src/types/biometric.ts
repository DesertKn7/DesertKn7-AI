export type Modality = 'face' | 'voice' | 'dual';

export type DecisionStatus = 'verified' | 'uncertain' | 'unknown' | 'no_profiles' | 'idle';

export type AppView = 'recognize' | 'profiles' | 'agent' | 'history' | 'privacy';

export type ThemeMode = 'light' | 'dark';

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
  confidence: number;
}

export interface FaceSampleMeta {
  id: string;
  createdAt: number;
  source: 'camera' | 'upload' | 'preset';
  quality: number;
  previewDataUrl?: string;
}

export interface VoiceSampleMeta {
  id: string;
  createdAt: number;
  source: 'microphone' | 'upload' | 'preset';
  durationSec: number;
  pitchHz: number;
  quality: number;
}

export interface BiometricProfile {
  id: string;
  name: string;
  role: string;
  createdAt: number;
  updatedAt: number;
  faceEmbedding: number[] | null;
  faceSampleCount: number;
  faceSamples: FaceSampleMeta[];
  voiceEmbedding: number[] | null;
  voiceSampleCount: number;
  voiceSamples: VoiceSampleMeta[];
  avatarDataUrl?: string;
  presetKey?: string;
  notes?: string;
}

export interface CandidateScore {
  profileId: string;
  name: string;
  role: string;
  score: number;
  faceScore: number | null;
  voiceScore: number | null;
  avatarDataUrl?: string;
}

export interface RecognitionResult {
  id: string;
  timestamp: number;
  modality: Modality;
  status: DecisionStatus;
  matchedProfileId: string | null;
  matchedName: string | null;
  matchedRole: string | null;
  score: number;
  margin: number;
  faceScore: number | null;
  voiceScore: number | null;
  thresholdUsed: number;
  faceLatencyMs: number | null;
  voiceLatencyMs: number | null;
  totalLatencyMs: number;
  quality: number;
  candidates: CandidateScore[];
  sourceLabel: string;
}

export interface PrivacySettings {
  faceThreshold: number;
  voiceThreshold: number;
  dualThreshold: number;
  faceWeight: number;
  uncertainBand: number;
  zeroRawMedia: boolean;
  autoLogHistory: boolean;
  theme: ThemeMode;
  passcodeHash: string | null;
  airGapStrict: boolean;
  agentProvider?: 'gemini' | 'custom' | 'local';
  agentModel?: string;
  agentThinkingLevel?: 'minimal' | 'low' | 'medium' | 'high';
}

export interface VoicePresetSpec {
  id: string;
  name: string;
  role: string;
  f0Hz: number;
  formants: [number, number, number];
  jitter: number;
  speakingRate: number;
  portraitUrl: string;
  description: string;
}

export interface FaceExtractionOutput {
  embedding: number[];
  box: BoundingBox;
  quality: number;
  latencyMs: number;
  detector: 'native' | 'local-ycbcr';
  livenessHint: number;
}

export interface VoiceExtractionOutput {
  embedding: number[];
  pitchHz: number;
  durationSec: number;
  voicedRatio: number;
  rmsEnergy: number;
  quality: number;
  latencyMs: number;
  spectrogram: number[][];
  waveform: number[];
}

export const DEFAULT_PRIVACY_SETTINGS: PrivacySettings = {
  faceThreshold: 0.74,
  voiceThreshold: 0.76,
  dualThreshold: 0.75,
  faceWeight: 0.5,
  uncertainBand: 0.06,
  zeroRawMedia: true,
  autoLogHistory: true,
  theme: 'light',
  passcodeHash: null,
  airGapStrict: true,
  agentProvider: 'gemini',
  agentModel: 'gemini-helium',
  agentThinkingLevel: 'low',
};
