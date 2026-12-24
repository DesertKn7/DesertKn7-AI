import { useCallback, useEffect, useRef, useState, type ChangeEvent } from 'react';
import {
  decisionLabel,
  evaluateMatch,
  formatLatency,
  formatScorePercent,
  getActiveThreshold,
} from '../engine/biometricEngine';
import {
  computeSquareCoverRect,
  createThumbnailDataUrl,
  loadImageElement,
  projectPointCover,
} from '../engine/faceEngine';
import {
  MultiFaceTracker,
  type FaceLandmarkPoint,
  type FacePoseInfo,
} from '../engine/faceTracker';
import { averageEmbeddings, updateCentroid } from '../engine/math';
import {
  detectAndEmbedFacesNeural,
  ensureNeuralModelsLoaded,
  subscribeNeuralModel,
  type NeuralModelSnapshot,
} from '../engine/neuralFaceEngine';
import {
  extractVoiceEmbeddingFromPcm,
  extractVoiceFromBlob,
  playPcmLocally,
  VOICE_SAMPLE_RATE,
} from '../engine/voiceEngine';
import type {
  BiometricProfile,
  DecisionStatus,
  FaceExtractionOutput,
  Modality,
  PrivacySettings,
  RecognitionResult,
  VoiceExtractionOutput,
} from '../types/biometric';
import { SpectrogramCanvas } from './SpectrogramCanvas';

interface RecognizeViewProps {
  profiles: BiometricProfile[];
  history: RecognitionResult[];
  settings: PrivacySettings;
  isOnline: boolean;
  onResult: (result: RecognitionResult) => void;
  onNavigateProfiles: () => void;
  onNavigateHistory: () => void;
  onQuickEnroll: () => void;
  onSaveProfile: (profile: BiometricProfile) => Promise<void>;
}

interface CapturedFaceShot {
  id: string;
  embedding: number[];
  quality: number;
  thumbDataUrl: string | null;
  createdAt: number;
}

interface TrackedFace {
  trackId: number;
  output: FaceExtractionOutput;
  status: DecisionStatus;
  label: string;
  score: number | null;
  landmarks: FaceLandmarkPoint[];
  expression: string | null;
  pose: FacePoseInfo | null;
  seenFrames: number;
}

function captureVideoFrameDataUrl(video: HTMLVideoElement): string | null {
  try {
    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, w, h);
    return canvas.toDataURL('image/jpeg', 0.85);
  } catch {
    return null;
  }
}

function formatShortTime(ts: number): string {
  try {
    return new Date(ts).toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return '';
  }
}

function boxColorForStatus(status: DecisionStatus): string {
  if (status === 'verified') return '#2b8a3e';
  if (status === 'uncertain') return '#d9480f';
  if (status === 'unknown') return '#c92a2a';
  return '#1793d1';
}

export function RecognizeView({
  profiles,
  history,
  settings,
  isOnline,
  onResult,
  onNavigateProfiles,
  onNavigateHistory,
  onQuickEnroll,
  onSaveProfile,
}: RecognizeViewProps) {
  const [modality, setModality] = useState<Modality>('dual');
  const [liveEnabled, setLiveEnabled] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showPoints, setShowPoints] = useState(true);
  const [railTab, setRailTab] = useState<'vault' | 'recent'>('vault');
  const [copiedJson, setCopiedJson] = useState(false);
  const [modelSnap, setModelSnap] = useState<NeuralModelSnapshot>({
    status: 'idle',
    backend: 'cpu',
    error: null,
  });

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const faceUploadRef = useRef<HTMLInputElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const previewImgRef = useRef<HTMLImageElement | null>(null);
  const liveLoopTimerRef = useRef<number | null>(null);
  const liveBusyRef = useRef(false);
  const liveEnabledRef = useRef(true);
  const autoStartedRef = useRef(false);
  const trackerRef = useRef(new MultiFaceTracker({ maxHistory: 5, boxAlpha: 0.45, maxMissed: 3 }));
  const sourceDimsRef = useRef<{ w: number; h: number }>({ w: 640, h: 480 });
  const profilesRef = useRef(profiles);
  const settingsRef = useRef(settings);
  const modalityRef = useRef(modality);
  const faceOutputRef = useRef<FaceExtractionOutput | null>(null);
  const voiceOutputRef = useRef<VoiceExtractionOutput | null>(null);
  const onResultRef = useRef(onResult);
  const lastLiveLogRef = useRef<{ key: string; at: number }>({ key: '', at: 0 });
  const captureFnRef = useRef<() => Promise<void>>(async () => {});

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [facePreviewUrl, setFacePreviewUrl] = useState<string>('');
  const [faceOutput, setFaceOutput] = useState<FaceExtractionOutput | null>(null);
  const [trackedFaces, setTrackedFaces] = useState<TrackedFace[]>([]);
  const [capturedShots, setCapturedShots] = useState<CapturedFaceShot[]>([]);
  const [captureTargetId, setCaptureTargetId] = useState<string>('__new__');
  const [captureNewName, setCaptureNewName] = useState('');
  const [captureNotice, setCaptureNotice] = useState('');
  const [savingShots, setSavingShots] = useState(false);

  const audioUploadRef = useRef<HTMLInputElement | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micChunksRef = useRef<Float32Array[]>([]);
  const micTotalSamplesRef = useRef(0);
  const liveTimerRef = useRef<number | null>(null);
  const liveVoiceEvalTimerRef = useRef<number | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [micError, setMicError] = useState('');
  const [liveLevels, setLiveLevels] = useState<number[]>([]);
  const [voiceOutput, setVoiceOutput] = useState<VoiceExtractionOutput | null>(null);
  const [lastPcm, setLastPcm] = useState<Float32Array | null>(null);

  const [isScanning, setIsScanning] = useState(false);
  const [dualError, setDualError] = useState('');
  const [currentResult, setCurrentResult] = useState<RecognitionResult | null>(null);
  const [sourceLabel, setSourceLabel] = useState<string>('');

  useEffect(() => {
    const unsub = subscribeNeuralModel(setModelSnap);
    void ensureNeuralModelsLoaded();
    return unsub;
  }, []);

  useEffect(() => { profilesRef.current = profiles; }, [profiles]);
  useEffect(() => { settingsRef.current = settings; }, [settings]);
  useEffect(() => { modalityRef.current = modality; }, [modality]);
  useEffect(() => { faceOutputRef.current = faceOutput; }, [faceOutput]);
  useEffect(() => { voiceOutputRef.current = voiceOutput; }, [voiceOutput]);
  useEffect(() => { liveEnabledRef.current = liveEnabled; }, [liveEnabled]);
  useEffect(() => { onResultRef.current = onResult; }, [onResult]);

  // Reset stale capture target if that identity was removed
  useEffect(() => {
    if (captureTargetId !== '__new__' && !profiles.some((p) => p.id === captureTargetId)) {
      setCaptureTargetId('__new__');
    }
  }, [profiles, captureTargetId]);

  const revokePreviewObjectUrl = useCallback(() => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
  }, []);

  const stopLiveLoop = useCallback(() => {
    if (liveLoopTimerRef.current !== null) {
      window.clearTimeout(liveLoopTimerRef.current);
      liveLoopTimerRef.current = null;
    }
    liveBusyRef.current = false;
  }, []);

  const stopCamera = useCallback(
    (clearVisual = true) => {
      stopLiveLoop();
      trackerRef.current.reset();
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      setCameraActive(false);
      if (clearVisual) {
        revokePreviewObjectUrl();
        setFacePreviewUrl('');
        setTrackedFaces([]);
        setFaceOutput(null);
        setCameraError('');
        const canvas = overlayCanvasRef.current;
        if (canvas) {
          const ctx = canvas.getContext('2d');
          if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
        if (!voiceOutputRef.current) {
          setCurrentResult(null);
          setSourceLabel('');
        }
      }
    },
    [revokePreviewObjectUrl, stopLiveLoop],
  );

  const stopMic = useCallback(() => {
    if (liveTimerRef.current !== null) {
      window.clearInterval(liveTimerRef.current);
      liveTimerRef.current = null;
    }
    if (liveVoiceEvalTimerRef.current !== null) {
      window.clearInterval(liveVoiceEvalTimerRef.current);
      liveVoiceEvalTimerRef.current = null;
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    if (micCtxRef.current) {
      void micCtxRef.current.close().catch(() => {});
      micCtxRef.current = null;
    }
    micTotalSamplesRef.current = 0;
    setIsRecording(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
      stopMic();
      revokePreviewObjectUrl();
    };
  }, [revokePreviewObjectUrl, stopCamera, stopMic]);

  // Draw EMA-smoothed square tracking boxes + optional 68-point facial landmarks
  const drawOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    const container = viewportRef.current;
    if (!canvas || !container) return;

    const vw = container.clientWidth;
    const vh = container.clientHeight;
    if (vw <= 0 || vh <= 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(vw * dpr) || canvas.height !== Math.round(vh * dpr)) {
      canvas.width = Math.round(vw * dpr);
      canvas.height = Math.round(vh * dpr);
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, vw, vh);

    if ((!showBoxes && !showPoints) || trackedFaces.length === 0 || (!cameraActive && !facePreviewUrl)) {
      return;
    }

    const srcW = sourceDimsRef.current.w;
    const srcH = sourceDimsRef.current.h;
    const mirror = cameraActive;

    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.textBaseline = 'middle';

    trackedFaces.forEach((item, idx) => {
      const color = boxColorForStatus(item.status);

      // Optional crisp 68-point neural facial landmarks
      if (showPoints && item.landmarks.length > 0) {
        ctx.fillStyle = color;
        for (let i = 0; i < item.landmarks.length; i++) {
          const p = projectPointCover(item.landmarks[i], srcW, srcH, vw, vh, mirror);
          ctx.fillRect(p.x - 1, p.y - 1, 2, 2);
        }
      }

      if (!showBoxes) return;

      const rect = computeSquareCoverRect(item.output.box, srcW, srcH, vw, vh, mirror);
      const corner = Math.max(10, Math.min(22, Math.round(rect.size * 0.18)));

      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(rect.x + 0.5, rect.y + 0.5, rect.size, rect.size);

      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(rect.x, rect.y + corner);
      ctx.lineTo(rect.x, rect.y);
      ctx.lineTo(rect.x + corner, rect.y);
      ctx.moveTo(rect.x + rect.size - corner, rect.y);
      ctx.lineTo(rect.x + rect.size, rect.y);
      ctx.lineTo(rect.x + rect.size, rect.y + corner);
      ctx.moveTo(rect.x, rect.y + rect.size - corner);
      ctx.lineTo(rect.x, rect.y + rect.size);
      ctx.lineTo(rect.x + corner, rect.y + rect.size);
      ctx.moveTo(rect.x + rect.size - corner, rect.y + rect.size);
      ctx.lineTo(rect.x + rect.size, rect.y + rect.size);
      ctx.lineTo(rect.x + rect.size, rect.y + rect.size - corner);
      ctx.stroke();

      const exprSuffix = item.expression ? ` · ${item.expression}` : '';
      const text =
        trackedFaces.length > 1 && item.score === null
          ? `face ${idx + 1}${exprSuffix}`
          : item.score !== null
            ? `${item.label} ${formatScorePercent(item.score)}${exprSuffix}`
            : `${item.label}${exprSuffix}`;
      const padX = 6;
      const tagH = 18;
      const textW = ctx.measureText(text).width;
      const tagW = Math.min(vw - 8, textW + padX * 2);
      const tagX = Math.max(2, Math.min(vw - tagW - 2, rect.x));
      const tagY = rect.y >= tagH + 4 ? rect.y - tagH - 1 : rect.y + 2;

      ctx.fillStyle = color;
      ctx.fillRect(tagX, tagY, tagW, tagH);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(text, tagX + padX, tagY + tagH / 2 + 0.5);
    });
  }, [cameraActive, facePreviewUrl, showBoxes, showPoints, trackedFaces]);

  useEffect(() => {
    drawOverlay();
  }, [drawOverlay]);

  useEffect(() => {
    const container = viewportRef.current;
    if (!container || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => drawOverlay());
    ro.observe(container);
    return () => ro.disconnect();
  }, [drawOverlay]);

  const evaluateTrackedStates = useCallback(
    (
      neuralFaces: Array<{
        output: FaceExtractionOutput;
        landmarks: FaceLandmarkPoint[];
        expression: string | null;
        pose: FacePoseInfo | null;
      }>,
      useTracker: boolean,
    ): { tracked: TrackedFace[]; primaryResult: RecognitionResult | null } => {
      const profs = profilesRef.current;
      const cfg = settingsRef.current;
      const voice = voiceOutputRef.current;
      const activeMod = modalityRef.current === 'voice' ? 'face' : modalityRef.current;

      const states = useTracker
        ? trackerRef.current.update(
            neuralFaces.map((f) => ({
              box: f.output.box,
              embedding: f.output.embedding,
              landmarks: f.landmarks,
              expression: f.expression,
              pose: f.pose,
            })),
          )
        : neuralFaces.map((f, idx) => ({
            id: idx + 1,
            box: f.output.box,
            smoothedEmbedding: f.output.embedding,
            embeddingHistory: [f.output.embedding],
            landmarks: f.landmarks,
            expression: f.expression,
            pose: f.pose,
            seenFrames: 1,
            missedFrames: 0,
            lastTimestamp: Date.now(),
          }));

      const tracked: TrackedFace[] = [];
      let primaryResult: RecognitionResult | null = null;

      for (let i = 0; i < states.length; i++) {
        const st = states[i];
        const baseOut = neuralFaces[Math.min(i, neuralFaces.length - 1)]?.output;
        const fusedFaceOutput: FaceExtractionOutput = {
          embedding: st.smoothedEmbedding,
          box: st.box,
          quality: st.pose?.poseQuality ?? baseOut?.quality ?? 0.8,
          latencyMs: baseOut?.latencyMs ?? 0,
          detector: 'native',
          livenessHint: st.pose?.poseQuality ?? baseOut?.livenessHint ?? 0.8,
        };

        const res = evaluateMatch({
          modality: activeMod === 'dual' && voice ? 'dual' : 'face',
          faceEmbedding: st.smoothedEmbedding,
          voiceEmbedding: activeMod === 'dual' ? (voice?.embedding ?? null) : null,
          profiles: profs,
          settings: cfg,
          faceLatencyMs: fusedFaceOutput.latencyMs,
          voiceLatencyMs: activeMod === 'dual' && voice ? voice.latencyMs : null,
          quality: fusedFaceOutput.quality,
          sourceLabel: useTracker ? 'neural:live' : 'neural:scan',
        });
        if (i === 0) primaryResult = res;

        const label =
          res.status === 'verified' || res.status === 'uncertain'
            ? (res.matchedName ?? 'match')
            : res.status === 'no_profiles'
              ? 'face'
              : 'unknown';

        tracked.push({
          trackId: st.id,
          output: fusedFaceOutput,
          status: res.status,
          label,
          score: res.status === 'no_profiles' ? null : res.score,
          landmarks: st.landmarks,
          expression: st.expression,
          pose: st.pose,
          seenFrames: st.seenFrames,
        });
      }

      return { tracked, primaryResult };
    },
    [],
  );

  const scheduleLiveFrame = useCallback(() => {
    stopLiveLoop();
    const tick = async () => {
      if (!liveEnabledRef.current) return;
      const video = videoRef.current;
      if (!video || !streamRef.current || video.readyState < 2 || liveBusyRef.current) {
        liveLoopTimerRef.current = window.setTimeout(() => { void tick(); }, 100);
        return;
      }

      liveBusyRef.current = true;
      try {
        const res = await detectAndEmbedFacesNeural(video, {
          inputSize: 320,
          scoreThreshold: 0.45,
          maxFaces: 5,
        });
        sourceDimsRef.current = { w: res.sourceWidth, h: res.sourceHeight };

        if (res.faces.length > 0) {
          const { tracked, primaryResult } = evaluateTrackedStates(res.faces, true);
          setTrackedFaces(tracked);
          setFaceOutput(tracked[0].output);
          if (primaryResult) {
            setCurrentResult(primaryResult);
            setSourceLabel('neural:live');
            if (profilesRef.current.length > 0 && primaryResult.status !== 'no_profiles') {
              const logKey = `${primaryResult.status}:${primaryResult.matchedProfileId ?? 'none'}`;
              const now = Date.now();
              if (logKey !== lastLiveLogRef.current.key || now - lastLiveLogRef.current.at > 10000) {
                lastLiveLogRef.current = { key: logKey, at: now };
                onResultRef.current(primaryResult);
              }
            }
          }
        } else {
          trackerRef.current.update([]);
          setTrackedFaces([]);
        }
      } catch {
        // Keep loop alive through transient frames while model finishes warming up
      } finally {
        liveBusyRef.current = false;
        if (liveEnabledRef.current) {
          liveLoopTimerRef.current = window.setTimeout(() => { void tick(); }, 110);
        }
      }
    };

    liveLoopTimerRef.current = window.setTimeout(() => { void tick(); }, 80);
  }, [evaluateTrackedStates, stopLiveLoop]);

  const runDecision = useCallback(
    (
      nextFace: FaceExtractionOutput | null,
      nextVoice: VoiceExtractionOutput | null,
      label: string,
      activeModality: Modality = modality,
      log = true,
    ) => {
      const result = evaluateMatch({
        modality: activeModality,
        faceEmbedding: nextFace?.embedding ?? null,
        voiceEmbedding: nextVoice?.embedding ?? null,
        profiles,
        settings,
        faceLatencyMs: activeModality === 'voice' ? null : (nextFace?.latencyMs ?? null),
        voiceLatencyMs: activeModality === 'face' ? null : (nextVoice?.latencyMs ?? null),
        quality:
          activeModality === 'face'
            ? (nextFace?.quality ?? 0.8)
            : activeModality === 'voice'
              ? (nextVoice?.quality ?? 0.8)
              : Number((((nextFace?.quality ?? 0.8) + (nextVoice?.quality ?? 0.8)) / 2).toFixed(2)),
        sourceLabel: label,
      });
      setCurrentResult(result);
      if (log) onResult(result);
      return result;
    },
    [modality, profiles, settings, onResult],
  );

  useEffect(() => {
    if (liveEnabled) return;
    if (!faceOutput && !voiceOutput) return;
    const result = evaluateMatch({
      modality,
      faceEmbedding: faceOutput?.embedding ?? null,
      voiceEmbedding: voiceOutput?.embedding ?? null,
      profiles,
      settings,
      faceLatencyMs: modality === 'voice' ? null : (faceOutput?.latencyMs ?? null),
      voiceLatencyMs: modality === 'face' ? null : (voiceOutput?.latencyMs ?? null),
      quality:
        modality === 'face'
          ? (faceOutput?.quality ?? 0.8)
          : modality === 'voice'
            ? (voiceOutput?.quality ?? 0.8)
            : Number((((faceOutput?.quality ?? 0.8) + (voiceOutput?.quality ?? 0.8)) / 2).toFixed(2)),
      sourceLabel,
    });
    setCurrentResult(result);
  }, [liveEnabled, modality, profiles, settings, faceOutput, voiceOutput, sourceLabel]);

  const attachMicStream = useCallback(async (audioStream: MediaStream, continuousEval = false) => {
    micStreamRef.current = audioStream;
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    micCtxRef.current = ctx;
    const sampleRate = ctx.sampleRate || VOICE_SAMPLE_RATE;
    const maxRollingSamples = Math.round(sampleRate * 3.0);
    const source = ctx.createMediaStreamSource(audioStream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 128;
    source.connect(analyser);

    const processor = ctx.createScriptProcessor(2048, 1, 1);
    micChunksRef.current = [];
    micTotalSamplesRef.current = 0;
    processor.onaudioprocess = (ev) => {
      const copy = new Float32Array(ev.inputBuffer.getChannelData(0));
      micChunksRef.current.push(copy);
      micTotalSamplesRef.current += copy.length;
      if (continuousEval) {
        while (micTotalSamplesRef.current > maxRollingSamples && micChunksRef.current.length > 1) {
          const dropped = micChunksRef.current.shift();
          if (dropped) micTotalSamplesRef.current -= dropped.length;
        }
      }
    };
    source.connect(processor);
    processor.connect(ctx.destination);

    setIsRecording(true);
    const freqBins = new Uint8Array(analyser.frequencyBinCount);
    liveTimerRef.current = window.setInterval(() => {
      analyser.getByteFrequencyData(freqBins);
      const bars: number[] = [];
      for (let i = 0; i < 40; i++) bars.push((freqBins[i] ?? 0) / 255);
      setLiveLevels(bars);
    }, 60);

    if (continuousEval) {
      liveVoiceEvalTimerRef.current = window.setInterval(() => {
        if (!liveEnabledRef.current) return;
        const chunks = micChunksRef.current;
        if (chunks.length === 0 || micTotalSamplesRef.current < Math.round(sampleRate * 0.7)) return;
        const merged = new Float32Array(micTotalSamplesRef.current);
        let offset = 0;
        for (const c of chunks) {
          merged.set(c, offset);
          offset += c.length;
        }
        let energy = 0;
        for (let i = 0; i < merged.length; i += 4) energy += merged[i] * merged[i];
        const rms = Math.sqrt(energy / Math.max(1, merged.length / 4));
        if (rms < 0.012) return;

        const nextVoice = extractVoiceEmbeddingFromPcm(merged, sampleRate);
        if (nextVoice.voicedRatio < 0.08) return;
        setVoiceOutput(nextVoice);
        voiceOutputRef.current = nextVoice;
        setSourceLabel('mic:live');

        const activeMod = modalityRef.current;
        const currentFace = activeMod === 'voice' ? null : faceOutputRef.current;
        const res = evaluateMatch({
          modality: activeMod,
          faceEmbedding: currentFace?.embedding ?? null,
          voiceEmbedding: nextVoice.embedding,
          profiles: profilesRef.current,
          settings: settingsRef.current,
          faceLatencyMs: activeMod === 'voice' ? null : (currentFace?.latencyMs ?? null),
          voiceLatencyMs: nextVoice.latencyMs,
          quality:
            activeMod === 'voice'
              ? nextVoice.quality
              : Number((((currentFace?.quality ?? 0.8) + nextVoice.quality) / 2).toFixed(2)),
          sourceLabel: 'live:auto',
        });
        setCurrentResult(res);
      }, 1100);
    }
  }, []);

  const startCamera = useCallback(
    async (enableLiveLoop = false) => {
      setCameraError('');
      setDualError('');
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setCameraError('camera unavailable — upload an image instead');
        return false;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
          if (videoRef.current.videoWidth > 0) {
            sourceDimsRef.current = {
              w: videoRef.current.videoWidth,
              h: videoRef.current.videoHeight,
            };
          }
        }
        setCameraActive(true);
        if (enableLiveLoop) {
          liveEnabledRef.current = true;
          scheduleLiveFrame();
        }
        return true;
      } catch {
        setCameraError('camera unavailable or denied — flip Live Test ON to retry or upload image');
        return false;
      }
    },
    [scheduleLiveFrame],
  );

  const toggleLiveMode = useCallback(
    async (next: boolean) => {
      if (!next) {
        liveEnabledRef.current = false;
        setLiveEnabled(false);
        stopCamera();
        stopMic();
        setLiveLevels([]);
        return;
      }

      setDualError('');
      setCameraError('');
      setMicError('');
      setLiveEnabled(true);
      liveEnabledRef.current = true;
      void ensureNeuralModelsLoaded();

      if (modalityRef.current === 'voice') {
        stopCamera();
        if (!navigator.mediaDevices?.getUserMedia) {
          setMicError('microphone unavailable — flip Live Test ON to retry');
          setLiveEnabled(false);
          liveEnabledRef.current = false;
          return;
        }
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
          if (!liveEnabledRef.current) {
            stream.getTracks().forEach((t) => t.stop());
            return;
          }
          await attachMicStream(stream, true);
        } catch {
          setMicError('microphone permission denied — flip Live Test ON to retry');
          setLiveEnabled(false);
          liveEnabledRef.current = false;
        }
        return;
      }

      if (modalityRef.current === 'face') {
        stopMic();
        setLiveLevels([]);
      }

      const camOk = await startCamera(true);
      if (!liveEnabledRef.current) {
        stopCamera();
        return;
      }
      if (!camOk) {
        setLiveEnabled(false);
        liveEnabledRef.current = false;
        return;
      }

      if (modalityRef.current === 'dual' && navigator.mediaDevices?.getUserMedia) {
        try {
          const audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
          if (liveEnabledRef.current && modalityRef.current === 'dual') {
            await attachMicStream(audioStream, true);
          } else {
            audioStream.getTracks().forEach((t) => t.stop());
          }
        } catch {
          setMicError('mic unavailable (face live active)');
        }
      }
    },
    [attachMicStream, startCamera, stopCamera, stopMic],
  );

  // Auto-start live testing on initial mount; switch turns it ON/OFF
  useEffect(() => {
    if (autoStartedRef.current) return;
    autoStartedRef.current = true;
    void toggleLiveMode(true);
  }, [toggleLiveMode]);

  const handleModalityChange = useCallback(
    (nextMod: Modality) => {
      setModality(nextMod);
      modalityRef.current = nextMod;
      if (!liveEnabledRef.current) return;

      if (nextMod === 'face') {
        stopMic();
        setLiveLevels([]);
        if (!streamRef.current) {
          void toggleLiveMode(true);
        }
      } else if (nextMod === 'voice') {
        stopCamera();
        if (!micStreamRef.current) {
          void toggleLiveMode(true);
        }
      } else {
        if (!streamRef.current) {
          void toggleLiveMode(true);
        } else if (!micStreamRef.current && navigator.mediaDevices?.getUserMedia) {
          void navigator.mediaDevices
            .getUserMedia({ audio: true })
            .then((audioStream) => {
              if (liveEnabledRef.current && modalityRef.current === 'dual' && !micStreamRef.current) {
                void attachMicStream(audioStream, true);
              } else {
                audioStream.getTracks().forEach((t) => t.stop());
              }
            })
            .catch(() => {
              setMicError('mic unavailable (face live active)');
            });
        }
      }
    },
    [attachMicStream, stopCamera, stopMic, toggleLiveMode],
  );

  const captureFromCamera = async () => {
    const video = videoRef.current;
    if (!video || !cameraActive || video.readyState < 2) return;
    setIsScanning(true);
    setCameraError('');
    setCaptureNotice('');
    try {
      const thumb = createThumbnailDataUrl(video) || captureVideoFrameDataUrl(video);
      const res = await detectAndEmbedFacesNeural(video, {
        inputSize: 416,
        scoreThreshold: 0.45,
        maxFaces: 6,
      });
      sourceDimsRef.current = { w: res.sourceWidth, h: res.sourceHeight };
      if (res.faces.length > 0) {
        const { tracked, primaryResult } = evaluateTrackedStates(res.faces, true);
        setTrackedFaces(tracked);
        setFaceOutput(tracked[0].output);
        setSourceLabel('camera:neural');
        const shot: CapturedFaceShot = {
          id: `shot_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          embedding: tracked[0].output.embedding,
          quality: tracked[0].output.quality,
          thumbDataUrl: thumb,
          createdAt: Date.now(),
        };
        const nextCount = capturedShots.length + 1;
        setCapturedShots((prev) => [...prev, shot]);
        setCaptureNotice(`captured photo #${nextCount} · q:${Math.round(shot.quality * 100)}%`);
        if (primaryResult?.matchedProfileId && captureTargetId === '__new__' && capturedShots.length === 0) {
          setCaptureTargetId(primaryResult.matchedProfileId);
        }
        runDecision(tracked[0].output, voiceOutput, 'camera:neural', modality === 'voice' ? 'face' : modality, true);
      } else {
        setCameraError('no real face detected in frame');
      }
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : 'neural capture failed');
    } finally {
      setIsScanning(false);
    }
  };

  captureFnRef.current = captureFromCamera;

  const handleSaveCapturedShots = async () => {
    if (capturedShots.length === 0) return;
    setCameraError('');
    setSavingShots(true);
    try {
      const avgEmbedding = averageEmbeddings(capturedShots.map((s) => s.embedding));
      const now = Date.now();
      const newMetas = capturedShots.map((s) => ({
        id: s.id,
        createdAt: s.createdAt,
        source: 'camera' as const,
        quality: s.quality,
      }));
      const firstThumb = capturedShots[0]?.thumbDataUrl ?? undefined;

      if (captureTargetId !== '__new__') {
        const existing = profiles.find((p) => p.id === captureTargetId);
        if (!existing) {
          setCameraError('selected identity no longer exists');
          return;
        }
        const compatible =
          existing.faceEmbedding && existing.faceEmbedding.length === avgEmbedding.length
            ? existing.faceEmbedding
            : null;
        const baseCount = compatible ? existing.faceSampleCount : 0;
        const baseSamples = compatible ? existing.faceSamples : [];
        const updated: BiometricProfile = {
          ...existing,
          updatedAt: now,
          faceEmbedding: updateCentroid(compatible, baseCount, avgEmbedding),
          faceSampleCount: baseCount + capturedShots.length,
          faceSamples: [...baseSamples, ...newMetas],
          avatarDataUrl: settings.zeroRawMedia
            ? existing.avatarDataUrl
            : (existing.avatarDataUrl ?? firstThumb),
        };
        await onSaveProfile(updated);
        setCaptureNotice(`saved +${capturedShots.length} photo${capturedShots.length === 1 ? '' : 's'} to ${existing.name}`);
      } else {
        const cleanName = captureNewName.trim();
        if (!cleanName) {
          setCameraError('enter a name or pick an existing identity to save photos');
          return;
        }
        const created: BiometricProfile = {
          id: `prof_${now}_${Math.random().toString(36).slice(2, 6)}`,
          name: cleanName,
          role: 'member',
          createdAt: now,
          updatedAt: now,
          faceEmbedding: avgEmbedding,
          faceSampleCount: capturedShots.length,
          faceSamples: newMetas,
          voiceEmbedding: null,
          voiceSampleCount: 0,
          voiceSamples: [],
          avatarDataUrl: settings.zeroRawMedia ? undefined : firstThumb,
        };
        await onSaveProfile(created);
        setCaptureNewName('');
        setCaptureTargetId(created.id);
        setCaptureNotice(`created ${cleanName} with ${capturedShots.length} photo${capturedShots.length === 1 ? '' : 's'}`);
      }
      setCapturedShots([]);
    } catch {
      setCameraError('failed to save captured photos');
    } finally {
      setSavingShots(false);
    }
  };

  const handleFaceUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setCameraError('');
    setDualError('');
    setLiveEnabled(false);
    liveEnabledRef.current = false;
    stopCamera(false);
    revokePreviewObjectUrl();
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    setFacePreviewUrl(url);
    setIsScanning(true);
    try {
      const img = await loadImageElement(url);
      const res = await detectAndEmbedFacesNeural(img, {
        inputSize: 416,
        scoreThreshold: 0.4,
        maxFaces: 6,
      });
      sourceDimsRef.current = { w: res.sourceWidth, h: res.sourceHeight };
      if (res.faces.length > 0) {
        const { tracked } = evaluateTrackedStates(res.faces, false);
        setTrackedFaces(tracked);
        setFaceOutput(tracked[0].output);
        const label = `file:${file.name.slice(0, 18)}`;
        setSourceLabel(label);
        runDecision(tracked[0].output, voiceOutput, label, modality === 'voice' ? 'face' : modality, true);
      } else {
        setTrackedFaces([]);
        setCameraError('no human face detected in image');
      }
    } catch {
      setCameraError('failed to analyze image with local neural model');
    } finally {
      setIsScanning(false);
    }
  };

  const startMicRecording = async () => {
    setMicError('');
    setDualError('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setMicError('microphone unavailable — upload an audio file instead');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      await attachMicStream(stream);
    } catch {
      setMicError('microphone permission denied — upload an audio file instead');
    }
  };

  const finishMicRecording = () => {
    const sampleRate = micCtxRef.current?.sampleRate ?? VOICE_SAMPLE_RATE;
    const chunks = micChunksRef.current;
    stopMic();
    setLiveLevels([]);
    if (modalityRef.current === 'voice') {
      setLiveEnabled(false);
      liveEnabledRef.current = false;
    }

    if (chunks.length === 0) {
      setMicError('empty audio buffer');
      return;
    }

    const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    setLastPcm(merged);
    const voice = extractVoiceEmbeddingFromPcm(merged, sampleRate);
    setVoiceOutput(voice);
    setSourceLabel('mic:live');
    runDecision(faceOutput, voice, 'mic:live', modality === 'face' ? 'voice' : modality, true);
  };

  const handleAudioUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setMicError('');
    setDualError('');
    setIsScanning(true);
    try {
      const voice = await extractVoiceFromBlob(file);
      setVoiceOutput(voice);
      setLastPcm(null);
      const label = `audio:${file.name.slice(0, 18)}`;
      setSourceLabel(label);
      runDecision(faceOutput, voice, label, modality === 'face' ? 'voice' : modality, true);
    } catch {
      setMicError('failed to decode audio');
    } finally {
      setIsScanning(false);
    }
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === 'd') handleModalityChange('dual');
      else if (e.key === 'f') handleModalityChange('face');
      else if (e.key === 'v') handleModalityChange('voice');
      else if (e.key === 'b') setShowBoxes((prev) => !prev);
      else if (e.key === 'p') setShowPoints((prev) => !prev);
      else if (e.key === 'l') void toggleLiveMode(!liveEnabledRef.current);
      else if (e.key === 'c' && streamRef.current) {
        void captureFnRef.current();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleModalityChange, toggleLiveMode]);

  const threshold = getActiveThreshold(modality, settings);
  const showFace = modality === 'dual' || modality === 'face';
  const showVoice = modality === 'dual' || modality === 'voice';
  const primaryFace = trackedFaces[0] ?? null;

  const statusColor =
    currentResult?.status === 'verified'
      ? 'text-[#2b8a3e] dark:text-[#69db7c]'
      : currentResult?.status === 'uncertain'
        ? 'text-[#d9480f] dark:text-[#ffa94d]'
        : currentResult?.status === 'unknown'
          ? 'text-[#c92a2a] dark:text-[#ff8787]'
          : 'text-[#555555] dark:text-[#9ca3af]';

  const barColor =
    currentResult?.status === 'verified'
      ? 'bg-[#2b8a3e] dark:bg-[#51cf66]'
      : currentResult?.status === 'uncertain'
        ? 'bg-[#d9480f] dark:bg-[#ffa94d]'
        : currentResult?.status === 'unknown'
          ? 'bg-[#c92a2a] dark:bg-[#ff6b6b]'
          : 'bg-[#888888]';

  const jsonPayload = currentResult
    ? JSON.stringify(
        {
          engine: modelSnap.status === 'ready' ? `resnet34-128d/${modelSnap.backend}` : 'local',
          status: currentResult.status,
          modality: currentResult.modality,
          matched: Boolean(currentResult.matchedProfileId),
          profile_id: currentResult.matchedProfileId,
          name: currentResult.matchedName,
          score: currentResult.score,
          face_score: currentResult.faceScore,
          voice_score: currentResult.voiceScore,
          faces_detected: trackedFaces.length,
          expression: primaryFace?.expression ?? null,
          pose: primaryFace?.pose ?? null,
          margin: currentResult.margin,
          threshold: currentResult.thresholdUsed,
          latency_ms: currentResult.totalLatencyMs,
          source: currentResult.sourceLabel,
          timestamp: new Date(currentResult.timestamp).toISOString(),
        },
        null,
        2,
      )
    : '';

  const handleCopyJson = async () => {
    if (!jsonPayload) return;
    try {
      await navigator.clipboard.writeText(jsonPayload);
      setCopiedJson(true);
      window.setTimeout(() => setCopiedJson(false), 1500);
    } catch { /* ignore */ }
  };

  const recentEntries = history.slice(0, 6);
  const vaultPreview = profiles.slice(0, 6);

  const neuralStatusLabel =
    modelSnap.status === 'ready'
      ? `cnn:${modelSnap.backend}`
      : modelSnap.status === 'loading'
        ? 'cnn:loading'
        : modelSnap.status === 'error'
          ? 'cnn:error'
          : 'cnn:init';

  return (
    <div className="flex flex-col gap-3 lg:h-[calc(100vh-44px-24px)] lg:min-h-[600px]">
      {/* Compact top control bar */}
      <div className="flex shrink-0 flex-col gap-2.5 border-b border-[#d4d4d4] pb-2.5 sm:flex-row sm:items-center sm:justify-between dark:border-[#2e3238]">
        <div className="flex flex-col gap-0.5 sm:flex-row sm:items-baseline sm:gap-3 min-w-0">
          <h1 className="text-sm font-semibold text-[#111111] dark:text-[#f0f0f0] whitespace-nowrap">
            Local Recognition
          </h1>
          <p className="font-mono text-[11px] text-[#666666] dark:text-[#9ca3af] truncate">
            {isOnline ? 'offline-ready' : 'offline'} · {profiles.length} profile{profiles.length === 1 ? '' : 's'} · {neuralStatusLabel}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 self-start sm:self-auto">
          <button
            type="button"
            role="switch"
            aria-checked={liveEnabled}
            aria-label="Toggle live test"
            onClick={() => void toggleLiveMode(!liveEnabled)}
            className="inline-flex min-h-[32px] items-center gap-2 border border-[#c4c4c4] bg-white px-2.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#f0f0f0] dark:border-[#34383f] dark:bg-[#141618] dark:text-[#e6e6e6] dark:hover:bg-[#24272c] whitespace-nowrap shrink-0 cursor-pointer"
          >
            <span>Live Test</span>
            <span
              className={`relative inline-flex h-[16px] w-[30px] items-center border transition-colors ${
                liveEnabled
                  ? 'border-[#1793d1] bg-[#1793d1]'
                  : 'border-[#9a9a9a] bg-[#e5e5e5] dark:border-[#555b66] dark:bg-[#2a2e35]'
              }`}
            >
              <span
                className={`h-[12px] w-[12px] bg-white transition-transform ${
                  liveEnabled ? 'translate-x-[15px]' : 'translate-x-[1px]'
                }`}
              />
            </span>
            <span
              className={`font-mono text-[10px] font-semibold uppercase ${
                liveEnabled ? 'text-[#1793d1]' : 'text-[#666666] dark:text-[#9ca3af]'
              }`}
            >
              {liveEnabled ? 'ON' : 'OFF'}
            </span>
          </button>

          <div
            role="group"
            aria-label="Recognition modality"
            className="inline-flex items-center border border-[#c4c4c4] bg-white dark:border-[#34383f] dark:bg-[#141618]"
          >
            {(
              [
                { id: 'dual', label: 'Dual' },
                { id: 'face', label: 'Face' },
                { id: 'voice', label: 'Voice' },
              ] as const
            ).map((item, idx) => {
              const active = modality === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => handleModalityChange(item.id)}
                  className={`min-h-[30px] px-3 text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer ${
                    idx > 0 ? 'border-l border-[#c4c4c4] dark:border-[#34383f]' : ''
                  } ${
                    active
                      ? 'bg-[#111111] text-white dark:bg-[#e6e6e6] dark:text-[#111111]'
                      : 'text-[#333333] hover:bg-[#eeeeee] dark:text-[#d0d5dc] dark:hover:bg-[#24272c]'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {dualError && (
        <p role="alert" className="shrink-0 border border-[#e0b4b4] bg-[#fff5f5] px-3 py-1.5 font-mono text-xs text-[#c92a2a] dark:border-[#5c2b2e] dark:bg-[#2a1719] dark:text-[#ff8787]">
          {dualError}
        </p>
      )}

      {/* Full-height tiling workspace */}
      <div className="grid flex-1 grid-cols-1 gap-3 lg:min-h-0 lg:grid-cols-[minmax(0,1fr)_370px] xl:grid-cols-[minmax(0,1fr)_400px]">
        {showFace ? (
          <section
            aria-labelledby="face-sensor-heading"
            className="flex flex-col border border-[#cfcfcf] bg-white p-3 lg:min-h-0 dark:border-[#2e3238] dark:bg-[#202327]"
          >
            <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#e5e5e5] pb-2 dark:border-[#2e3238]">
              <div className="flex items-center gap-2.5">
                <h2 id="face-sensor-heading" className="text-xs font-semibold uppercase tracking-wider text-[#333333] dark:text-[#d0d5dc]">
                  Face
                </h2>
                <span className="font-mono text-[11px] tabular-nums text-[#666666] dark:text-[#9ca3af]">
                  {trackedFaces.length > 0
                    ? `${trackedFaces.length} face${trackedFaces.length === 1 ? '' : 's'}`
                    : cameraActive
                      ? 'scanning'
                      : 'idle'}
                </span>
                {primaryFace?.pose?.guidance && (
                  <span
                    className={`font-mono text-[11px] ${
                      primaryFace.pose.guidance === 'ready'
                        ? 'text-[#2b8a3e] dark:text-[#69db7c]'
                        : 'text-[#d9480f] dark:text-[#ffa94d]'
                    }`}
                  >
                    {primaryFace.pose.guidance}
                  </span>
                )}
              </div>

              <div className="flex items-center gap-2.5">
                <button
                  type="button"
                  role="switch"
                  aria-checked={showBoxes}
                  aria-label="Toggle face square overlay"
                  onClick={() => setShowBoxes((prev) => !prev)}
                  className="inline-flex items-center gap-1 font-mono text-[11px] text-[#444444] hover:text-[#111111] dark:text-[#b5bcc5] dark:hover:text-white cursor-pointer"
                >
                  <span>Boxes</span>
                  <span
                    className={`border px-1 py-0.5 text-[10px] font-semibold uppercase leading-none ${
                      showBoxes
                        ? 'border-[#1793d1] bg-[#1793d1] text-white'
                        : 'border-[#c4c4c4] bg-[#f4f4f4] text-[#666666] dark:border-[#3d424a] dark:bg-[#141618] dark:text-[#9ca3af]'
                    }`}
                  >
                    {showBoxes ? 'ON' : 'OFF'}
                  </span>
                </button>
                <button
                  type="button"
                  role="switch"
                  aria-checked={showPoints}
                  aria-label="Toggle 68-point facial landmarks"
                  onClick={() => setShowPoints((prev) => !prev)}
                  className="inline-flex items-center gap-1 font-mono text-[11px] text-[#444444] hover:text-[#111111] dark:text-[#b5bcc5] dark:hover:text-white cursor-pointer"
                >
                  <span>Points</span>
                  <span
                    className={`border px-1 py-0.5 text-[10px] font-semibold uppercase leading-none ${
                      showPoints
                        ? 'border-[#1793d1] bg-[#1793d1] text-white'
                        : 'border-[#c4c4c4] bg-[#f4f4f4] text-[#666666] dark:border-[#3d424a] dark:bg-[#141618] dark:text-[#9ca3af]'
                    }`}
                  >
                    {showPoints ? 'ON' : 'OFF'}
                  </span>
                </button>
                <span className="font-mono text-[11px] tabular-nums text-[#666666] dark:text-[#9ca3af]">
                  {faceOutput ? formatLatency(faceOutput.latencyMs) : '0.0 ms'}
                </span>
              </div>
            </div>

            <div
              ref={viewportRef}
              className="relative mt-2.5 flex-1 min-h-[340px] lg:min-h-0 w-full overflow-hidden border border-[#d0d0d0] bg-[#f8f8f8] dark:border-[#2e3238] dark:bg-[#141618]"
            >
              <video
                ref={videoRef}
                playsInline
                muted
                className={`h-full w-full object-cover scale-x-[-1] ${cameraActive ? 'block' : 'hidden'}`}
              />
              {!cameraActive && facePreviewUrl && (
                <img
                  ref={previewImgRef}
                  src={facePreviewUrl}
                  alt="Face input preview for local recognition"
                  referrerPolicy="no-referrer"
                  onLoad={drawOverlay}
                  className="h-full w-full object-cover"
                />
              )}
              {!cameraActive && !facePreviewUrl && (
                <div className="flex h-full w-full flex-col items-center justify-center p-6 text-center">
                  <div className="relative flex h-44 w-44 sm:h-52 sm:w-52 items-center justify-center">
                    <span aria-hidden="true" className="absolute left-0 top-0 h-6 w-6 border-l-2 border-t-2 border-[#999999] dark:border-[#555b66]" />
                    <span aria-hidden="true" className="absolute right-0 top-0 h-6 w-6 border-r-2 border-t-2 border-[#999999] dark:border-[#555b66]" />
                    <span aria-hidden="true" className="absolute bottom-0 left-0 h-6 w-6 border-b-2 border-l-2 border-[#999999] dark:border-[#555b66]" />
                    <span aria-hidden="true" className="absolute bottom-0 right-0 h-6 w-6 border-b-2 border-r-2 border-[#999999] dark:border-[#555b66]" />
                    <span className="font-mono text-xs text-[#666666] dark:text-[#8b929c]">
                      {modelSnap.status === 'loading' ? 'loading cnn…' : 'no frame'}
                    </span>
                  </div>
                  <p className="mt-4 font-mono text-xs text-[#666666] dark:text-[#8b929c]">
                    resnet-34 128d · 68-pt landmarks · start camera or upload image
                  </p>
                </div>
              )}

              <canvas
                ref={overlayCanvasRef}
                aria-hidden="true"
                data-testid="face-overlay-canvas"
                className="pointer-events-none absolute inset-0 h-full w-full"
              />
            </div>

            {cameraError && (
              <p role="alert" className="mt-2 shrink-0 font-mono text-xs text-[#c92a2a] dark:text-[#ff8787]">
                {cameraError}
              </p>
            )}

            {captureNotice && !cameraError && (
              <p role="status" className="mt-2 shrink-0 font-mono text-[11px] text-[#2b8a3e] dark:text-[#69db7c]">
                {captureNotice}
              </p>
            )}

            <div className="mt-2.5 flex shrink-0 flex-wrap items-center justify-between gap-2">
              <dl className="flex flex-wrap items-center gap-x-3.5 gap-y-1 font-mono text-[11px] tabular-nums text-[#333333] dark:text-[#e6e6e6]">
                <div>
                  <dt className="inline text-[#666666] dark:text-[#9ca3af]">model </dt>
                  <dd className="inline">{neuralStatusLabel}</dd>
                </div>
                <div>
                  <dt className="inline text-[#666666] dark:text-[#9ca3af]">quality </dt>
                  <dd className="inline">{faceOutput ? `${Math.round(faceOutput.quality * 100)}%` : '—'}</dd>
                </div>
                <div>
                  <dt className="inline text-[#666666] dark:text-[#9ca3af]">pose </dt>
                  <dd className="inline">
                    {primaryFace?.pose
                      ? `y:${primaryFace.pose.yawDeg}° p:${primaryFace.pose.pitchDeg}°`
                      : '—'}
                  </dd>
                </div>
                <div>
                  <dt className="inline text-[#666666] dark:text-[#9ca3af]">expr </dt>
                  <dd className="inline">{primaryFace?.expression ?? '—'}</dd>
                </div>
              </dl>

              <div className="flex items-center gap-2">
                {cameraActive ? (
                  <>
                    <button
                      type="button"
                      disabled={isScanning}
                      onClick={() => void captureFromCamera()}
                      className="min-h-[34px] rounded-[2px] bg-[#1793d1] px-3.5 text-xs font-medium text-white hover:bg-[#137cb1] disabled:opacity-60 whitespace-nowrap cursor-pointer"
                    >
                      {isScanning
                        ? 'Capturing…'
                        : capturedShots.length > 0
                          ? `Capture (${capturedShots.length})`
                          : 'Capture'}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setLiveEnabled(false);
                        liveEnabledRef.current = false;
                        stopCamera(true);
                      }}
                      className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] whitespace-nowrap cursor-pointer"
                    >
                      Stop
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={() => void toggleLiveMode(true)}
                    className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] dark:hover:bg-[#353a42] whitespace-nowrap cursor-pointer"
                  >
                    Use Camera
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => faceUploadRef.current?.click()}
                  className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] dark:hover:bg-[#353a42] whitespace-nowrap cursor-pointer"
                >
                  Upload Image
                </button>
                <input
                  ref={faceUploadRef}
                  type="file"
                  accept="image/*"
                  onChange={(e) => void handleFaceUpload(e)}
                  className="hidden"
                  aria-hidden="true"
                />
              </div>
            </div>

            {capturedShots.length > 0 && (
              <div className="mt-2.5 flex shrink-0 flex-col gap-2 border-t border-[#e5e5e5] pt-2.5 sm:flex-row sm:items-center sm:justify-between dark:border-[#2e3238]">
                <div className="flex items-center gap-2 min-w-0 overflow-x-auto py-0.5">
                  {capturedShots.map((shot, idx) => (
                    <div key={shot.id} className="relative shrink-0">
                      {shot.thumbDataUrl ? (
                        <img
                          src={shot.thumbDataUrl}
                          alt={`Captured shot ${idx + 1}`}
                          className="h-9 w-9 border border-[#c4c4c4] object-cover scale-x-[-1] dark:border-[#3d424a]"
                        />
                      ) : (
                        <span className="flex h-9 w-9 items-center justify-center border border-[#c4c4c4] font-mono text-[10px] dark:border-[#3d424a]">
                          {idx + 1}
                        </span>
                      )}
                      <button
                        type="button"
                        aria-label={`Remove captured photo ${idx + 1}`}
                        onClick={() =>
                          setCapturedShots((prev) => prev.filter((item) => item.id !== shot.id))
                        }
                        className="absolute -right-1 -top-1 flex h-4 w-4 items-center justify-center border border-[#c4c4c4] bg-[#141618] font-mono text-[10px] leading-none text-white hover:bg-[#c92a2a] cursor-pointer"
                      >
                        ×
                      </button>
                    </div>
                  ))}
                  <span className="shrink-0 font-mono text-[11px] text-[#555555] dark:text-[#9ca3af]">
                    {capturedShots.length} photo{capturedShots.length === 1 ? '' : 's'}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <select
                    aria-label="Save captured photos to identity"
                    value={captureTargetId}
                    onChange={(e) => setCaptureTargetId(e.target.value)}
                    className="min-h-[30px] rounded-[2px] border border-[#c4c4c4] bg-white px-2 text-xs text-[#111111] dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
                  >
                    {profiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                    <option value="__new__">+ New identity…</option>
                  </select>

                  {captureTargetId === '__new__' && (
                    <input
                      type="text"
                      value={captureNewName}
                      onChange={(e) => setCaptureNewName(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          void handleSaveCapturedShots();
                        }
                      }}
                      placeholder="Person name"
                      aria-label="New identity name for captured photos"
                      className="min-h-[30px] w-32 rounded-[2px] border border-[#c4c4c4] bg-white px-2 text-xs text-[#111111] dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
                    />
                  )}

                  <button
                    type="button"
                    disabled={savingShots}
                    onClick={() => void handleSaveCapturedShots()}
                    className="min-h-[30px] rounded-[2px] bg-[#1793d1] px-3 text-xs font-medium text-white hover:bg-[#137cb1] disabled:opacity-60 whitespace-nowrap cursor-pointer"
                  >
                    {savingShots ? 'Saving…' : 'Save Photos'}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setCapturedShots([]);
                      setCaptureNotice('');
                    }}
                    className="min-h-[30px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-2.5 text-xs text-[#333333] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] cursor-pointer"
                  >
                    Clear
                  </button>
                </div>
              </div>
            )}
          </section>
        ) : (
          <section
            aria-labelledby="voice-main-heading"
            className="flex flex-col border border-[#cfcfcf] bg-white p-3 lg:min-h-0 dark:border-[#2e3238] dark:bg-[#202327]"
          >
            <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[#e5e5e5] pb-2 dark:border-[#2e3238]">
              <h2 id="voice-main-heading" className="text-xs font-semibold uppercase tracking-wider text-[#333333] dark:text-[#d0d5dc]">
                Voice
              </h2>
              <span className="font-mono text-[11px] tabular-nums text-[#666666] dark:text-[#9ca3af]">
                {voiceOutput ? formatLatency(voiceOutput.latencyMs) : 'idle'}
              </span>
            </div>

            <div className="mt-2.5 flex-1 min-h-[260px] lg:min-h-0">
              <SpectrogramCanvas
                spectrogram={voiceOutput?.spectrogram ?? []}
                waveform={voiceOutput?.waveform ?? []}
                liveLevels={liveLevels}
                isRecording={isRecording}
                dark={settings.theme === 'dark'}
                heightClass="h-[260px] lg:h-full"
              />
            </div>

            <div className="mt-2.5 flex shrink-0 flex-wrap items-center justify-between gap-3">
              <dl className="flex items-center gap-4 font-mono text-xs tabular-nums text-[#333333] dark:text-[#e6e6e6]">
                <div>
                  <dt className="inline text-[11px] text-[#666666] dark:text-[#9ca3af]">f0 </dt>
                  <dd className="inline">{voiceOutput ? `${voiceOutput.pitchHz} Hz` : '—'}</dd>
                </div>
                <div>
                  <dt className="inline text-[11px] text-[#666666] dark:text-[#9ca3af]">len </dt>
                  <dd className="inline">{voiceOutput ? `${voiceOutput.durationSec.toFixed(2)} s` : '—'}</dd>
                </div>
                <div>
                  <dt className="inline text-[11px] text-[#666666] dark:text-[#9ca3af]">voiced </dt>
                  <dd className="inline">{voiceOutput ? `${Math.round(voiceOutput.voicedRatio * 100)}%` : '—'}</dd>
                </div>
              </dl>

              <div className="flex items-center gap-2">
                {isRecording ? (
                  <button
                    type="button"
                    onClick={finishMicRecording}
                    className="min-h-[34px] rounded-[2px] bg-[#c92a2a] px-3.5 text-xs font-medium text-white hover:bg-[#a61e1e] whitespace-nowrap cursor-pointer"
                  >
                    Stop &amp; Match
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void startMicRecording()}
                    className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] whitespace-nowrap cursor-pointer"
                  >
                    Record Voice
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => audioUploadRef.current?.click()}
                  className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] whitespace-nowrap cursor-pointer"
                >
                  Audio
                </button>
                <input
                  ref={audioUploadRef}
                  type="file"
                  accept="audio/*"
                  onChange={(e) => void handleAudioUpload(e)}
                  className="hidden"
                  aria-hidden="true"
                />

                {lastPcm && !isRecording && (
                  <button
                    type="button"
                    onClick={() => playPcmLocally(lastPcm)}
                    aria-label="Play captured voice sample"
                    className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] whitespace-nowrap cursor-pointer"
                  >
                    Play
                  </button>
                )}
              </div>
            </div>

            {micError && (
              <p role="alert" className="mt-2 shrink-0 font-mono text-xs text-[#c92a2a] dark:text-[#ff8787]">
                {micError}
              </p>
            )}
          </section>
        )}

        {/* Right rail */}
        <aside className="flex flex-col gap-3 lg:min-h-0">
          {showFace && showVoice && (
            <section
              aria-labelledby="voice-sensor-heading"
              className="shrink-0 border border-[#cfcfcf] bg-white p-3 dark:border-[#2e3238] dark:bg-[#202327]"
            >
              <div className="flex items-center justify-between gap-2 border-b border-[#e5e5e5] pb-2 dark:border-[#2e3238]">
                <h2 id="voice-sensor-heading" className="text-xs font-semibold uppercase tracking-wider text-[#333333] dark:text-[#d0d5dc]">
                  Voice
                </h2>
                <span className="font-mono text-[11px] tabular-nums text-[#666666] dark:text-[#9ca3af]">
                  {voiceOutput ? formatLatency(voiceOutput.latencyMs) : isRecording ? 'listening' : 'denoise ready'}
                </span>
              </div>

              <div className="mt-2">
                <SpectrogramCanvas
                  spectrogram={voiceOutput?.spectrogram ?? []}
                  waveform={voiceOutput?.waveform ?? []}
                  liveLevels={liveLevels}
                  isRecording={isRecording}
                  dark={settings.theme === 'dark'}
                  heightClass="h-[112px]"
                />
              </div>

              <dl className="mt-2 grid grid-cols-3 gap-2 font-mono text-[11px]">
                <div>
                  <dt className="text-[#666666] dark:text-[#9ca3af]">f0</dt>
                  <dd className="tabular-nums text-[#111111] dark:text-[#f0f0f0]">
                    {voiceOutput ? `${voiceOutput.pitchHz} Hz` : '—'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[#666666] dark:text-[#9ca3af]">len</dt>
                  <dd className="tabular-nums text-[#111111] dark:text-[#f0f0f0]">
                    {voiceOutput ? `${voiceOutput.durationSec.toFixed(2)} s` : '—'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[#666666] dark:text-[#9ca3af]">voiced</dt>
                  <dd className="tabular-nums text-[#111111] dark:text-[#f0f0f0]">
                    {voiceOutput ? `${Math.round(voiceOutput.voicedRatio * 100)}%` : '—'}
                  </dd>
                </div>
              </dl>

              {micError && (
                <p role="alert" className="mt-1.5 font-mono text-[11px] text-[#c92a2a] dark:text-[#ff8787]">
                  {micError}
                </p>
              )}

              <div className="mt-2 flex gap-2">
                {isRecording ? (
                  <button
                    type="button"
                    onClick={finishMicRecording}
                    className="min-h-[32px] flex-1 rounded-[2px] bg-[#c92a2a] px-3 text-xs font-medium text-white hover:bg-[#a61e1e] whitespace-nowrap cursor-pointer"
                  >
                    Stop &amp; Match
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void startMicRecording()}
                    className="min-h-[32px] flex-1 rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] dark:hover:bg-[#353a42] whitespace-nowrap cursor-pointer"
                  >
                    Record Voice
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => audioUploadRef.current?.click()}
                  className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] dark:hover:bg-[#353a42] whitespace-nowrap cursor-pointer"
                >
                  Audio
                </button>
                <input
                  ref={audioUploadRef}
                  type="file"
                  accept="audio/*"
                  onChange={(e) => void handleAudioUpload(e)}
                  className="hidden"
                  aria-hidden="true"
                />

                {lastPcm && !isRecording && (
                  <button
                    type="button"
                    onClick={() => playPcmLocally(lastPcm)}
                    aria-label="Play captured voice sample"
                    className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] dark:hover:bg-[#353a42] whitespace-nowrap cursor-pointer"
                  >
                    Play
                  </button>
                )}
              </div>
            </section>
          )}

          {/* Result card */}
          <section
            aria-labelledby="decision-heading"
            className="shrink-0 border border-[#cfcfcf] bg-white p-3 dark:border-[#2e3238] dark:bg-[#202327]"
          >
            <div className="flex items-center justify-between gap-2 border-b border-[#e5e5e5] pb-2 dark:border-[#2e3238]">
              <h2 id="decision-heading" className="text-xs font-semibold uppercase tracking-wider text-[#333333] dark:text-[#d0d5dc]">
                Result
              </h2>
              <span className="font-mono text-[11px] tabular-nums text-[#666666] dark:text-[#9ca3af]">
                {currentResult ? formatLatency(currentResult.totalLatencyMs) : '0.0 ms'}
              </span>
            </div>

            <div className="mt-2.5 border-b border-[#e5e5e5] pb-3 dark:border-[#2e3238]">
              <div className={`font-mono text-[11px] font-semibold uppercase ${statusColor}`}>
                <span data-testid="decision-status-label">
                  {currentResult
                    ? decisionLabel(currentResult.status)
                    : profiles.length === 0
                      ? 'Vault Empty'
                      : 'Ready'}
                </span>
              </div>

              <div className="mt-1 flex items-baseline justify-between gap-2">
                <p
                  data-testid="matched-identity-name"
                  className="text-base font-semibold text-[#111111] dark:text-white truncate"
                >
                  {currentResult?.status === 'verified' || currentResult?.status === 'uncertain'
                    ? currentResult.matchedName
                    : currentResult?.status === 'no_profiles'
                      ? 'No Profiles'
                      : currentResult
                        ? 'Unknown'
                        : profiles.length === 0
                          ? 'No Profiles'
                          : 'Idle'}
                </p>
                <span className="font-mono text-base font-semibold tabular-nums text-[#111111] dark:text-[#f0f0f0] shrink-0">
                  {currentResult ? formatScorePercent(currentResult.score) : '—'}
                </span>
              </div>

              <p className="mt-0.5 font-mono text-[11px] text-[#666666] dark:text-[#9ca3af] truncate">
                {currentResult
                  ? `${currentResult.sourceLabel} · thr ${formatScorePercent(threshold)}`
                  : `awaiting input · thr ${formatScorePercent(threshold)}`}
              </p>

              <div className="relative mt-2.5 h-2 w-full bg-[#e5e5e5] dark:bg-[#2e3238]">
                <div
                  className={`h-full transition-all duration-150 ${barColor}`}
                  style={{ width: `${Math.min(100, Math.round((currentResult?.score ?? 0) * 100))}%` }}
                />
                <div
                  aria-hidden="true"
                  style={{ left: `${Math.min(99, Math.max(1, threshold * 100))}%` }}
                  className="absolute -top-0.5 h-3 w-[2px] bg-[#111111] dark:bg-white"
                />
              </div>
            </div>

            <dl className="mt-2.5 grid grid-cols-3 gap-2 font-mono text-[11px]">
              <div>
                <dt className="text-[#666666] dark:text-[#9ca3af]">face</dt>
                <dd className="tabular-nums text-[#111111] dark:text-[#f0f0f0]">
                  {formatScorePercent(currentResult?.faceScore ?? null)}
                </dd>
              </div>
              <div>
                <dt className="text-[#666666] dark:text-[#9ca3af]">voice</dt>
                <dd className="tabular-nums text-[#111111] dark:text-[#f0f0f0]">
                  {formatScorePercent(currentResult?.voiceScore ?? null)}
                </dd>
              </div>
              <div>
                <dt className="text-[#666666] dark:text-[#9ca3af]">margin</dt>
                <dd className="tabular-nums text-[#111111] dark:text-[#f0f0f0]">
                  {currentResult ? `+${(currentResult.margin * 100).toFixed(1)}%` : '—'}
                </dd>
              </div>
            </dl>

            {(profiles.length === 0 || currentResult?.status === 'unknown' || currentResult?.status === 'no_profiles') && (
              <button
                type="button"
                onClick={onQuickEnroll}
                className="mt-3 w-full min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] dark:hover:bg-[#353a42] cursor-pointer"
              >
                {profiles.length === 0 ? 'Enroll first person' : 'Enroll this identity'}
              </button>
            )}

            {currentResult && (
              <details className="mt-2.5 border-t border-[#e5e5e5] pt-2 dark:border-[#2e3238]">
                <summary className="cursor-pointer font-mono text-[11px] text-[#555555] hover:text-[#111111] dark:text-[#9ca3af] dark:hover:text-[#f0f0f0]">
                  Output JSON
                </summary>
                <div className="mt-2">
                  <pre className="max-h-36 overflow-auto vektor-scroll border border-[#d4d4d4] bg-[#f6f6f6] p-2 font-mono text-[10px] leading-relaxed text-[#222222] dark:border-[#2e3238] dark:bg-[#141618] dark:text-[#d0d5dc]">
                    {jsonPayload}
                  </pre>
                  <button
                    type="button"
                    onClick={() => void handleCopyJson()}
                    className="mt-1.5 min-h-[28px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-2.5 text-[11px] font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] cursor-pointer"
                  >
                    {copiedJson ? 'Copied' : 'Copy JSON'}
                  </button>
                </div>
              </details>
            )}
          </section>

          {/* Expanding tabbed Vault / Recent Checks card */}
          <section
            aria-label="Vault and recent checks"
            className="flex flex-1 min-h-[140px] flex-col overflow-hidden border border-[#cfcfcf] bg-white p-3 dark:border-[#2e3238] dark:bg-[#202327]"
          >
            <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[#e5e5e5] pb-2 dark:border-[#2e3238]">
              <div role="tablist" aria-label="Vault and recent tabs" className="flex items-center gap-3">
                <button
                  type="button"
                  role="tab"
                  aria-selected={railTab === 'vault'}
                  onClick={() => setRailTab('vault')}
                  className={`text-xs font-semibold uppercase tracking-wider cursor-pointer ${
                    railTab === 'vault'
                      ? 'text-[#111111] dark:text-white'
                      : 'text-[#777777] hover:text-[#333333] dark:text-[#8b929c] dark:hover:text-[#d0d5dc]'
                  }`}
                >
                  Vault ({profiles.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={railTab === 'recent'}
                  onClick={() => setRailTab('recent')}
                  className={`text-xs font-semibold uppercase tracking-wider cursor-pointer ${
                    railTab === 'recent'
                      ? 'text-[#111111] dark:text-white'
                      : 'text-[#777777] hover:text-[#333333] dark:text-[#8b929c] dark:hover:text-[#d0d5dc]'
                  }`}
                >
                  Recent ({history.length})
                </button>
              </div>

              <button
                type="button"
                onClick={railTab === 'vault' ? onNavigateProfiles : onNavigateHistory}
                className="text-xs text-[#1793d1] hover:underline cursor-pointer"
              >
                {railTab === 'vault' ? 'Manage' : 'History'}
              </button>
            </div>

            <div className="mt-2 flex-1 overflow-y-auto vektor-scroll">
              {railTab === 'vault' ? (
                vaultPreview.length > 0 ? (
                  <ul className="divide-y divide-[#efefef] dark:divide-[#2e3238]">
                    {vaultPreview.map((profile) => (
                      <li key={profile.id} className="flex items-center justify-between gap-2 py-2 text-xs">
                        <span className="truncate font-medium text-[#1a1a1a] dark:text-[#e6e6e6]">
                          {profile.name}
                        </span>
                        <span className="shrink-0 font-mono text-[11px] tabular-nums text-[#666666] dark:text-[#9ca3af]">
                          {profile.faceEmbedding?.length === 128 ? 'nn' : profile.faceEmbedding ? 'old' : '—'} · f:{profile.faceSampleCount} v:{profile.voiceSampleCount}
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <div className="flex h-full flex-col items-start justify-center gap-1">
                    <p className="font-mono text-xs text-[#666666] dark:text-[#9ca3af]">
                      no enrolled profiles
                    </p>
                    <p className="font-mono text-[11px] text-[#777777] dark:text-[#8b929c]">
                      d dual · f face · v voice · c capture
                    </p>
                    <p className="font-mono text-[11px] text-[#777777] dark:text-[#8b929c]">
                      l live · b boxes · p points
                    </p>
                  </div>
                )
              ) : recentEntries.length > 0 ? (
                <ul className="divide-y divide-[#efefef] dark:divide-[#2e3238]">
                  {recentEntries.map((entry) => (
                    <li key={entry.id} className="flex items-center justify-between gap-2 py-2 text-xs">
                      <span className="truncate text-[#1a1a1a] dark:text-[#e6e6e6]">
                        {entry.matchedName ?? decisionLabel(entry.status)}
                      </span>
                      <span className="shrink-0 font-mono text-[11px] tabular-nums text-[#666666] dark:text-[#9ca3af]">
                        {entry.modality} · {formatScorePercent(entry.score)} · {formatShortTime(entry.timestamp)}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <div className="flex h-full flex-col items-start justify-center gap-1">
                  <p className="font-mono text-xs text-[#666666] dark:text-[#9ca3af]">
                    no checks logged yet
                  </p>
                  <p className="font-mono text-[11px] text-[#777777] dark:text-[#8b929c]">
                    auto live test runs when Live Test is ON
                  </p>
                </div>
              )}
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
