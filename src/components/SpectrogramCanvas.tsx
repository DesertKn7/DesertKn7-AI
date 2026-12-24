import { useEffect, useRef } from 'react';

interface SpectrogramCanvasProps {
  spectrogram: number[][];
  waveform: number[];
  liveLevels?: number[];
  isRecording?: boolean;
  dark?: boolean;
  label?: string;
  heightClass?: string;
}

export function SpectrogramCanvas({
  spectrogram,
  waveform,
  liveLevels = [],
  isRecording = false,
  dark = false,
  label = 'Voice spectrogram and waveform',
  heightClass = 'h-[152px]',
}: SpectrogramCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const drawRef = useRef<() => void>(() => {});

  useEffect(() => {
    const draw = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = canvas.clientWidth || 400;
      const height = canvas.clientHeight || 152;
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      ctx.fillStyle = dark ? '#141618' : '#f8f8f8';
      ctx.fillRect(0, 0, width, height);

      ctx.strokeStyle = dark ? 'rgba(255, 255, 255, 0.06)' : 'rgba(0, 0, 0, 0.06)';
      ctx.lineWidth = 1;
      for (let i = 1; i < 4; i++) {
        const y = Math.round((height * i) / 4) + 0.5;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
      }

      const specTop = 6;
      const specHeight = Math.max(40, height * 0.58);
      const waveTop = specTop + specHeight + 8;
      const waveHeight = Math.max(18, height - waveTop - 6);

      if (spectrogram.length > 0) {
        const cols = spectrogram.length;
        const rows = spectrogram[0].length;
        const cw = width / cols;
        const ch = specHeight / rows;

        for (let c = 0; c < cols; c++) {
          const slice = spectrogram[c];
          for (let r = 0; r < rows; r++) {
            const val = slice[r];
            if (val < 0.08) continue;
            const x = c * cw;
            const y = specTop + (rows - 1 - r) * ch;
            const alpha = Math.min(0.95, 0.14 + val * 0.82);
            ctx.fillStyle = `rgba(23, 147, 209, ${alpha.toFixed(2)})`;
            ctx.fillRect(x, y, Math.max(1, cw - 0.5), Math.max(1, ch - 0.5));
          }
        }
      } else if (isRecording && liveLevels.length > 0) {
        const bars = liveLevels.length;
        const bw = width / bars;
        for (let i = 0; i < bars; i++) {
          const amp = Math.max(0.05, Math.min(1, liveLevels[i]));
          const bh = amp * specHeight;
          ctx.fillStyle = '#1793d1';
          ctx.fillRect(i * bw + 1, specTop + specHeight - bh, Math.max(2, bw - 2), bh);
        }
      } else {
        ctx.fillStyle = dark ? '#737982' : '#666666';
        ctx.font = '11px "IBM Plex Mono", monospace';
        ctx.textAlign = 'center';
        ctx.fillText('no signal', width / 2, specTop + specHeight / 2 + 4);
      }

      ctx.strokeStyle = dark ? 'rgba(255, 255, 255, 0.08)' : 'rgba(0, 0, 0, 0.08)';
      ctx.beginPath();
      ctx.moveTo(0, waveTop - 4);
      ctx.lineTo(width, waveTop - 4);
      ctx.stroke();

      const midY = waveTop + waveHeight / 2;
      const waveData = isRecording && liveLevels.length > 0 ? liveLevels : waveform;
      if (waveData.length > 0) {
        const count = waveData.length;
        const step = width / count;
        ctx.fillStyle = isRecording ? '#c92a2a' : '#1793d1';
        for (let i = 0; i < count; i++) {
          const amp = Math.max(0.04, Math.min(1, waveData[i]));
          const h = amp * (waveHeight - 4);
          ctx.fillRect(i * step + 0.5, midY - h / 2, Math.max(1.5, step - 1.5), h);
        }
      } else {
        ctx.strokeStyle = dark ? '#3a3f47' : '#bbbbbb';
        ctx.beginPath();
        ctx.moveTo(0, midY);
        ctx.lineTo(width, midY);
        ctx.stroke();
      }
    };

    drawRef.current = draw;
    draw();
  }, [spectrogram, waveform, liveLevels, isRecording, dark]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => drawRef.current());
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  return (
    <canvas
      ref={canvasRef}
      role="img"
      aria-label={label}
      data-testid="voice-spectrogram-canvas"
      className={`block ${heightClass} w-full border border-[#d0d0d0] dark:border-[#2e3238]`}
    />
  );
}
