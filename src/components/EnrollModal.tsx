import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  createThumbnailDataUrl,
  loadImageElement,
} from '../engine/faceEngine';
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
  VOICE_SAMPLE_RATE,
} from '../engine/voiceEngine';
import type {
  BiometricProfile,
  FaceSampleMeta,
  PrivacySettings,
  VoiceSampleMeta,
} from '../types/biometric';

interface EnrollModalProps {
  open: boolean;
  existingProfile: BiometricProfile | null;
  settings: PrivacySettings;
  onClose: () => void;
  onSaveProfile: (profile: BiometricProfile) => Promise<void>;
}

export function EnrollModal({
  open,
  existingProfile,
  settings,
  onClose,
  onSaveProfile,
}: EnrollModalProps) {
  const [name, setName] = useState('');
  const [role, setRole] = useState('');
  const [notes, setNotes] = useState('');
  const [clearExistingFace, setClearExistingFace] = useState(false);
  const [clearExistingVoice, setClearExistingVoice] = useState(false);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const [busyFace, setBusyFace] = useState(false);
  const [modelSnap, setModelSnap] = useState<NeuralModelSnapshot>({
    status: 'idle',
    backend: 'cpu',
    error: null,
  });

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const faceUploadRef = useRef<HTMLInputElement | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [capturedFaceVectors, setCapturedFaceVectors] = useState<number[][]>([]);
  const [faceMetaList, setFaceMetaList] = useState<FaceSampleMeta[]>([]);
  const [faceHint, setFaceHint] = useState('');
  const [faceThumb, setFaceThumb] = useState<string | undefined>(undefined);

  const audioUploadRef = useRef<HTMLInputElement | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micChunksRef = useRef<Float32Array[]>([]);
  const [isRecording, setIsRecording] = useState(false);
  const [voiceEmbedding, setVoiceEmbedding] = useState<number[] | null>(null);
  const [voiceMeta, setVoiceMeta] = useState<VoiceSampleMeta | null>(null);

  useEffect(() => {
    const unsub = subscribeNeuralModel(setModelSnap);
    return unsub;
  }, []);

  const cleanupStreams = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    if (micCtxRef.current) {
      void micCtxRef.current.close().catch(() => {});
      micCtxRef.current = null;
    }
    setCameraActive(false);
    setIsRecording(false);
  };

  useEffect(() => {
    if (!open) {
      cleanupStreams();
      return;
    }
    void ensureNeuralModelsLoaded();
    setError('');
    setFaceHint('');
    setCapturedFaceVectors([]);
    setFaceMetaList([]);
    setVoiceEmbedding(null);
    setVoiceMeta(null);

    if (existingProfile) {
      setName(existingProfile.name);
      setRole(existingProfile.role);
      setNotes(existingProfile.notes ?? '');
      setFaceThumb(existingProfile.avatarDataUrl);
    } else {
      setName('');
      setRole('');
      setNotes('');
      setFaceThumb(undefined);
    }
    setClearExistingFace(false);
    setClearExistingVoice(false);
  }, [open, existingProfile]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        cleanupStreams();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  useEffect(() => () => cleanupStreams(), []);

  if (!open) return null;

  const handleStartCamera = async () => {
    setError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
    } catch {
      setError('Camera unavailable.');
    }
  };

  const handleCaptureCamera = async () => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) return;
    setError('');
    setBusyFace(true);
    try {
      const result = await detectAndEmbedFacesNeural(video, {
        inputSize: 320,
        scoreThreshold: 0.45,
        maxFaces: 2,
      });
      if (result.faces.length === 0) {
        setError('No clear face detected — face the camera with better light.');
        return;
      }
      const primary = result.faces[0];
      setCapturedFaceVectors((prev) => [...prev, primary.output.embedding]);
      setFaceMetaList((prev) => [
        ...prev,
        {
          id: `fs_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          createdAt: Date.now(),
          source: 'camera' as const,
          quality: primary.output.quality,
        },
      ]);
      setFaceHint(
        `${primary.pose.guidance} · q:${Math.round(primary.output.quality * 100)}% · 128d nn`,
      );
      if (!settings.zeroRawMedia && !faceThumb) {
        setFaceThumb(createThumbnailDataUrl(video));
      }
    } catch {
      setError('Neural face capture failed.');
    } finally {
      setBusyFace(false);
    }
  };

  const handleFaceUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setError('');
    setBusyFace(true);
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImageElement(url);
      const result = await detectAndEmbedFacesNeural(img, {
        inputSize: 416,
        scoreThreshold: 0.4,
        maxFaces: 2,
      });
      if (result.faces.length === 0) {
        setError('No face detected in that image.');
        return;
      }
      const primary = result.faces[0];
      setCapturedFaceVectors((prev) => [...prev, primary.output.embedding]);
      setFaceMetaList((prev) => [
        ...prev,
        {
          id: `fs_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          createdAt: Date.now(),
          source: 'upload' as const,
          quality: primary.output.quality,
        },
      ]);
      setFaceHint(
        `${primary.pose.guidance} · q:${Math.round(primary.output.quality * 100)}% · 128d nn`,
      );
      if (!settings.zeroRawMedia && !faceThumb) {
        setFaceThumb(createThumbnailDataUrl(img));
      }
    } catch {
      setError('Image decode failed.');
    } finally {
      setBusyFace(false);
      URL.revokeObjectURL(url);
    }
  };

  const handleStartMic = async () => {
    setError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micStreamRef.current = stream;
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      micCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(2048, 1, 1);
      micChunksRef.current = [];
      processor.onaudioprocess = (ev) => {
        micChunksRef.current.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      source.connect(processor);
      processor.connect(ctx.destination);
      setIsRecording(true);
    } catch {
      setError('Microphone unavailable.');
    }
  };

  const handleStopMic = () => {
    const rate = micCtxRef.current?.sampleRate ?? VOICE_SAMPLE_RATE;
    const chunks = micChunksRef.current;
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    if (micCtxRef.current) {
      void micCtxRef.current.close().catch(() => {});
      micCtxRef.current = null;
    }
    setIsRecording(false);
    if (chunks.length === 0) {
      setError('Empty audio capture.');
      return;
    }
    const total = chunks.reduce((a, b) => a + b.length, 0);
    const merged = new Float32Array(total);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    const voice = extractVoiceEmbeddingFromPcm(merged, rate);
    setVoiceEmbedding(voice.embedding);
    setVoiceMeta({
      id: `vs_${Date.now()}`,
      createdAt: Date.now(),
      source: 'microphone',
      durationSec: voice.durationSec,
      pitchHz: voice.pitchHz,
      quality: voice.quality,
    });
  };

  const handleAudioUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setError('');
    try {
      const voice = await extractVoiceFromBlob(file);
      setVoiceEmbedding(voice.embedding);
      setVoiceMeta({
        id: `vs_${Date.now()}`,
        createdAt: Date.now(),
        source: 'upload',
        durationSec: voice.durationSec,
        pitchHz: voice.pitchHz,
        quality: voice.quality,
      });
    } catch {
      setError('Audio decode failed.');
    }
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const cleanName = name.trim();
    if (!cleanName) {
      setError('Name required.');
      return;
    }

    setSaving(true);
    try {
      const now = Date.now();
      const newFaceVec =
        capturedFaceVectors.length > 0 ? averageEmbeddings(capturedFaceVectors) : null;

      const baseExistingFace = clearExistingFace ? null : (existingProfile?.faceEmbedding ?? null);
      const baseFaceCount = clearExistingFace ? 0 : (existingProfile?.faceSampleCount ?? 0);
      const baseFaceSamples = clearExistingFace ? [] : (existingProfile?.faceSamples ?? []);

      // Replace legacy 207-dim template cleanly if re-enrolling with 128-dim neural vector
      const compatibleExistingFace =
        baseExistingFace &&
        newFaceVec &&
        baseExistingFace.length === newFaceVec.length
          ? baseExistingFace
          : null;
      const compatibleFaceCount = compatibleExistingFace ? baseFaceCount : 0;

      const nextFaceEmb = newFaceVec
        ? updateCentroid(compatibleExistingFace, compatibleFaceCount, newFaceVec)
        : baseExistingFace;

      const baseExistingVoice = clearExistingVoice ? null : (existingProfile?.voiceEmbedding ?? null);
      const baseVoiceCount = clearExistingVoice ? 0 : (existingProfile?.voiceSampleCount ?? 0);
      const baseVoiceSamples = clearExistingVoice ? [] : (existingProfile?.voiceSamples ?? []);

      const nextVoiceEmb = voiceEmbedding
        ? updateCentroid(baseExistingVoice, baseVoiceCount, voiceEmbedding)
        : baseExistingVoice;

      const profile: BiometricProfile = {
        id: existingProfile?.id ?? `prof_${now}_${Math.random().toString(36).slice(2, 6)}`,
        name: cleanName,
        role: role.trim() || 'member',
        notes: notes.trim() || undefined,
        createdAt: existingProfile?.createdAt ?? now,
        updatedAt: now,
        faceEmbedding: nextFaceEmb,
        faceSampleCount: newFaceVec ? compatibleFaceCount + capturedFaceVectors.length : baseFaceCount,
        faceSamples: newFaceVec
          ? [...(compatibleExistingFace ? baseFaceSamples : []), ...faceMetaList]
          : baseFaceSamples,
        voiceEmbedding: nextVoiceEmb,
        voiceSampleCount: baseVoiceCount + (voiceEmbedding ? 1 : 0),
        voiceSamples: [...baseVoiceSamples, ...(voiceMeta ? [voiceMeta] : [])],
        avatarDataUrl: clearExistingFace
          ? undefined
          : settings.zeroRawMedia
            ? existingProfile?.avatarDataUrl
            : faceThumb,
      };

      await onSaveProfile(profile);
      cleanupStreams();
      onClose();
    } catch {
      setError('Failed to save template.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="enroll-modal-title"
      onClick={() => {
        cleanupStreams();
        onClose();
      }}
      className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/45 p-0 sm:p-4"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="max-h-[92vh] w-full max-w-md overflow-y-auto vektor-scroll border border-[#bdbdbd] bg-white p-5 dark:border-[#3a3f47] dark:bg-[#22252a]"
      >
        <div className="flex items-center justify-between gap-4 border-b border-[#e5e5e5] pb-2.5 dark:border-[#2e3238]">
          <div>
            <h2 id="enroll-modal-title" className="text-sm font-semibold text-[#111111] dark:text-[#f0f0f0]">
              {existingProfile ? `Edit identity: ${existingProfile.name}` : 'Add identity'}
            </h2>
            <p className="mt-0.5 font-mono text-[10px] text-[#666666] dark:text-[#9ca3af]">
              {modelSnap.status === 'ready'
                ? `neural 128d ready (${modelSnap.backend})`
                : modelSnap.status === 'loading'
                  ? 'loading local neural models…'
                  : 'local biometric enrollment'}
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              cleanupStreams();
              onClose();
            }}
            className="text-xs text-[#555555] hover:text-[#111111] dark:text-[#9ca3af] dark:hover:text-[#f0f0f0] cursor-pointer"
          >
            Close
          </button>
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 space-y-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="enroll-name" className="block text-xs text-[#333333] dark:text-[#d0d5dc]">
                Name
              </label>
              <input
                id="enroll-name"
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Full name"
                className="mt-1 block w-full min-h-[36px] rounded-[2px] border border-[#c4c4c4] bg-white px-2.5 text-xs text-[#111111] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
              />
            </div>
            <div>
              <label htmlFor="enroll-role" className="block text-xs text-[#333333] dark:text-[#d0d5dc]">
                Role
              </label>
              <input
                id="enroll-role"
                type="text"
                value={role}
                onChange={(e) => setRole(e.target.value)}
                placeholder="Optional"
                className="mt-1 block w-full min-h-[36px] rounded-[2px] border border-[#c4c4c4] bg-white px-2.5 text-xs text-[#111111] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
              />
            </div>
          </div>

          <div>
            <label htmlFor="enroll-notes" className="block text-xs text-[#333333] dark:text-[#d0d5dc]">
              Notes
            </label>
            <input
              id="enroll-notes"
              type="text"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Optional notes, tags, or access info"
              className="mt-1 block w-full min-h-[36px] rounded-[2px] border border-[#c4c4c4] bg-white px-2.5 text-xs text-[#111111] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
            />
          </div>

          <div className="space-y-2 border-t border-[#e5e5e5] pt-3 dark:border-[#2e3238]">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#333333] dark:text-[#d0d5dc]">Face (optional, unlimited angles)</span>
              <div className="flex items-center gap-2">
                <span className="font-mono text-[11px] text-[#555555] dark:text-[#9ca3af]">
                  {capturedFaceVectors.length > 0
                    ? `+${capturedFaceVectors.length} shot${capturedFaceVectors.length === 1 ? '' : 's'}`
                    : existingProfile?.faceEmbedding && !clearExistingFace
                      ? `${existingProfile.faceSampleCount} saved`
                      : 'none'}
                </span>
                {existingProfile?.faceEmbedding && !clearExistingFace && (
                  <button
                    type="button"
                    onClick={() => setClearExistingFace(true)}
                    className="font-mono text-[10px] text-[#c92a2a] hover:underline dark:text-[#ff8787] cursor-pointer"
                  >
                    clear
                  </button>
                )}
              </div>
            </div>

            {cameraActive && (
              <video
                ref={videoRef}
                playsInline
                muted
                className="h-44 w-full border border-[#c4c4c4] bg-black object-cover scale-x-[-1] dark:border-[#34383f]"
              />
            )}

            {faceThumb && !clearExistingFace && (
              <div className="flex items-center justify-between gap-2 border border-[#e5e5e5] bg-[#f8f8f8] p-2 dark:border-[#2e3238] dark:bg-[#141618]">
                <div className="flex items-center gap-2.5 min-w-0">
                  <img
                    src={faceThumb}
                    alt="Face preview"
                    className="h-10 w-10 shrink-0 border border-[#c4c4c4] object-cover dark:border-[#34383f]"
                  />
                  <span className="truncate font-mono text-[11px] text-[#555555] dark:text-[#9ca3af]">
                    {capturedFaceVectors.length > 0
                      ? `${capturedFaceVectors.length} new shot${capturedFaceVectors.length === 1 ? '' : 's'} queued`
                      : 'current identity photo'}
                  </span>
                </div>
                {capturedFaceVectors.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setCapturedFaceVectors([]);
                      setFaceMetaList([]);
                      setFaceHint('');
                      setFaceThumb(existingProfile?.avatarDataUrl);
                    }}
                    className="font-mono text-[10px] text-[#c92a2a] hover:underline dark:text-[#ff8787] shrink-0 cursor-pointer"
                  >
                    discard
                  </button>
                )}
              </div>
            )}

            {faceHint && (
              <p className="font-mono text-[11px] text-[#2b8a3e] dark:text-[#69db7c]">
                {faceHint}
              </p>
            )}

            <p className="font-mono text-[10px] text-[#777777] dark:text-[#8b929c]">
              tip: capture 2–3 angles (straight, slight left/right) for best accuracy
            </p>

            <div className="flex gap-2">
              {cameraActive ? (
                <>
                  <button
                    type="button"
                    disabled={busyFace || modelSnap.status !== 'ready'}
                    onClick={() => void handleCaptureCamera()}
                    className="min-h-[34px] flex-1 rounded-[2px] bg-[#1793d1] px-3 text-xs font-medium text-white disabled:opacity-60 cursor-pointer"
                  >
                    {busyFace
                      ? 'Scanning…'
                      : capturedFaceVectors.length > 0
                        ? `Add Angle (${capturedFaceVectors.length})`
                        : 'Capture Face'}
                  </button>
                  <button
                    type="button"
                    onClick={cleanupStreams}
                    className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] cursor-pointer"
                  >
                    Stop
                  </button>
                </>
              ) : (
                <button
                  type="button"
                  onClick={() => void handleStartCamera()}
                  className="min-h-[34px] flex-1 rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] cursor-pointer"
                >
                  Camera
                </button>
              )}
              <button
                type="button"
                disabled={busyFace || modelSnap.status !== 'ready'}
                onClick={() => faceUploadRef.current?.click()}
                className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] disabled:opacity-60 cursor-pointer"
              >
                Upload photo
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

          <div className="space-y-2 border-t border-[#e5e5e5] pt-3 dark:border-[#2e3238]">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#333333] dark:text-[#d0d5dc]">Voice (optional)</span>
              <div className="flex items-center gap-2">
                <span className="font-mono text-[11px] text-[#555555] dark:text-[#9ca3af]">
                  {voiceEmbedding
                    ? `ok · ${voiceMeta?.pitchHz ?? 0}Hz`
                    : existingProfile?.voiceEmbedding && !clearExistingVoice
                      ? `${existingProfile.voiceSampleCount} saved`
                      : 'none'}
                </span>
                {existingProfile?.voiceEmbedding && !clearExistingVoice && (
                  <button
                    type="button"
                    onClick={() => setClearExistingVoice(true)}
                    className="font-mono text-[10px] text-[#c92a2a] hover:underline dark:text-[#ff8787] cursor-pointer"
                  >
                    clear
                  </button>
                )}
              </div>
            </div>

            <div className="flex gap-2">
              {isRecording ? (
                <button
                  type="button"
                  onClick={handleStopMic}
                  className="min-h-[34px] flex-1 rounded-[2px] bg-[#c92a2a] px-3 text-xs font-medium text-white cursor-pointer"
                >
                  Stop recording
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => void handleStartMic()}
                  className="min-h-[34px] flex-1 rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] cursor-pointer"
                >
                  Record
                </button>
              )}
              <button
                type="button"
                onClick={() => audioUploadRef.current?.click()}
                className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] cursor-pointer"
              >
                Upload audio
              </button>
              <input
                ref={audioUploadRef}
                type="file"
                accept="audio/*"
                onChange={(e) => void handleAudioUpload(e)}
                className="hidden"
                aria-hidden="true"
              />
            </div>
          </div>

          {error && (
            <p role="alert" className="font-mono text-xs text-[#c92a2a] dark:text-[#ff8787]">
              {error}
            </p>
          )}

          <div className="flex items-center justify-end gap-2 border-t border-[#e5e5e5] pt-3 dark:border-[#2e3238]">
            <button
              type="button"
              onClick={() => {
                cleanupStreams();
                onClose();
              }}
              className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving}
              className="min-h-[34px] rounded-[2px] bg-[#1793d1] px-4 text-xs font-medium text-white hover:bg-[#137cb1] disabled:opacity-60 cursor-pointer"
            >
              {saving ? 'Saving…' : 'Save'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
