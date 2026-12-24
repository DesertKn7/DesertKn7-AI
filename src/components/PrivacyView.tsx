import { useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  DEFAULT_PRIVACY_SETTINGS,
  type BiometricProfile,
  type PrivacySettings,
  type RecognitionResult,
} from '../types/biometric';
import {
  estimateVaultBytes,
  exportVaultPayload,
  formatBytes,
  hashPasscode,
  importVaultPayload,
} from '../utils/vaultStorage';
import { ConfirmDialog } from './ConfirmDialog';
import { PWAInstallButton } from './PWAInstallButton';

interface PrivacyViewProps {
  settings: PrivacySettings;
  profiles: BiometricProfile[];
  history: RecognitionResult[];
  isOnline: boolean;
  onUpdateSettings: (next: PrivacySettings) => void;
  onVaultImported: () => Promise<void>;
  onWipeVault: () => Promise<void>;
  onLockNow: () => void;
}

export function PrivacyView({
  settings,
  profiles,
  history,
  isOnline,
  onUpdateSettings,
  onVaultImported,
  onWipeVault,
  onLockNow,
}: PrivacyViewProps) {
  const importRef = useRef<HTMLInputElement | null>(null);
  const [pinInput, setPinInput] = useState('');
  const [pinMessage, setPinMessage] = useState('');
  const [vaultMessage, setVaultMessage] = useState('');
  const [confirmWipe, setConfirmWipe] = useState(false);

  const vaultSize = estimateVaultBytes(profiles, history);

  const handleSetPasscode = async (e?: FormEvent) => {
    e?.preventDefault();
    const clean = pinInput.trim();
    if (clean.length < 4) {
      setPinMessage('Minimum 4 characters required.');
      return;
    }
    const hash = await hashPasscode(clean);
    onUpdateSettings({ ...settings, passcodeHash: hash });
    setPinInput('');
    setPinMessage('Passcode saved.');
  };

  const handleRemovePasscode = () => {
    onUpdateSettings({ ...settings, passcodeHash: null });
    setPinMessage('Passcode removed.');
  };

  const handleExportVault = async () => {
    const payload = await exportVaultPayload();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `desertkn7-vault-${new Date().toISOString().slice(0, 10)}.json`;
    link.click();
    URL.revokeObjectURL(url);
    setVaultMessage('Backup saved locally.');
  };

  const handleImportFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      const summary = await importVaultPayload(text);
      await onVaultImported();
      setVaultMessage(`Restored ${summary.profilesCount} profile(s), ${summary.historyCount} log(s).`);
    } catch {
      setVaultMessage('Invalid backup JSON file.');
    }
  };

  return (
    <div className="space-y-4">
      <div className="border-b border-[#d4d4d4] pb-3 dark:border-[#2e3238]">
        <h1 className="text-base font-semibold text-[#111111] dark:text-[#f0f0f0]">
          Privacy &amp; Settings
        </h1>
        <p className="mt-0.5 font-mono text-xs text-[#666666] dark:text-[#9ca3af]">
          local inference · {formatBytes(vaultSize)} stored · {isOnline ? 'local-only' : 'offline'}
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Thresholds */}
        <section
          aria-labelledby="thresholds-heading"
          className="border border-[#cfcfcf] bg-white p-4 dark:border-[#2e3238] dark:bg-[#202327]"
        >
          <div className="flex items-center justify-between gap-2 pb-2.5 border-b border-[#e5e5e5] dark:border-[#2e3238]">
            <h2 id="thresholds-heading" className="text-xs font-semibold uppercase tracking-wider text-[#333333] dark:text-[#d0d5dc]">
              Thresholds
            </h2>
            <button
              type="button"
              onClick={() =>
                onUpdateSettings({
                  ...settings,
                  faceThreshold: DEFAULT_PRIVACY_SETTINGS.faceThreshold,
                  voiceThreshold: DEFAULT_PRIVACY_SETTINGS.voiceThreshold,
                  dualThreshold: DEFAULT_PRIVACY_SETTINGS.dualThreshold,
                  faceWeight: DEFAULT_PRIVACY_SETTINGS.faceWeight,
                  uncertainBand: DEFAULT_PRIVACY_SETTINGS.uncertainBand,
                })
              }
              className="font-mono text-[10px] text-[#1793d1] hover:underline cursor-pointer"
            >
              Reset defaults
            </button>
          </div>

          <div className="mt-4 space-y-4">
            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="face-threshold" className="text-[#222222] dark:text-[#e6e6e6]">
                  Face threshold
                </label>
                <span className="font-mono tabular-nums text-[#555555] dark:text-[#b5bcc5]">
                  {Math.round(settings.faceThreshold * 100)}%
                </span>
              </div>
              <input
                id="face-threshold"
                type="range"
                min={0.5}
                max={0.95}
                step={0.01}
                value={settings.faceThreshold}
                onChange={(e) =>
                  onUpdateSettings({ ...settings, faceThreshold: Number(e.target.value) })
                }
                className="mt-1.5 w-full accent-[#1793d1] cursor-pointer"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="voice-threshold" className="text-[#222222] dark:text-[#e6e6e6]">
                  Voice threshold
                </label>
                <span className="font-mono tabular-nums text-[#555555] dark:text-[#b5bcc5]">
                  {Math.round(settings.voiceThreshold * 100)}%
                </span>
              </div>
              <input
                id="voice-threshold"
                type="range"
                min={0.5}
                max={0.95}
                step={0.01}
                value={settings.voiceThreshold}
                onChange={(e) =>
                  onUpdateSettings({ ...settings, voiceThreshold: Number(e.target.value) })
                }
                className="mt-1.5 w-full accent-[#1793d1] cursor-pointer"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="dual-threshold" className="text-[#222222] dark:text-[#e6e6e6]">
                  Dual threshold
                </label>
                <span className="font-mono tabular-nums text-[#555555] dark:text-[#b5bcc5]">
                  {Math.round(settings.dualThreshold * 100)}%
                </span>
              </div>
              <input
                id="dual-threshold"
                type="range"
                min={0.5}
                max={0.95}
                step={0.01}
                value={settings.dualThreshold}
                onChange={(e) =>
                  onUpdateSettings({ ...settings, dualThreshold: Number(e.target.value) })
                }
                className="mt-1.5 w-full accent-[#1793d1] cursor-pointer"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="face-weight" className="text-[#222222] dark:text-[#e6e6e6]">
                  Fusion weight
                </label>
                <span className="font-mono tabular-nums text-[#555555] dark:text-[#b5bcc5]">
                  {Math.round(settings.faceWeight * 100)}% face / {Math.round((1 - settings.faceWeight) * 100)}% voice
                </span>
              </div>
              <input
                id="face-weight"
                type="range"
                min={0.2}
                max={0.8}
                step={0.05}
                value={settings.faceWeight}
                onChange={(e) =>
                  onUpdateSettings({ ...settings, faceWeight: Number(e.target.value) })
                }
                className="mt-1.5 w-full accent-[#1793d1] cursor-pointer"
              />
            </div>
          </div>
        </section>

        {/* System options */}
        <section
          aria-labelledby="privacy-toggles-heading"
          className="border border-[#cfcfcf] bg-white p-4 dark:border-[#2e3238] dark:bg-[#202327]"
        >
          <h2 id="privacy-toggles-heading" className="pb-2.5 border-b border-[#e5e5e5] text-xs font-semibold uppercase tracking-wider text-[#333333] dark:border-[#2e3238] dark:text-[#d0d5dc]">
            System
          </h2>

          <div className="divide-y divide-[#ececec] dark:divide-[#2e3238]">
            <label className="flex min-h-[48px] items-center justify-between gap-4 py-2 cursor-pointer">
              <div>
                <span className="block text-xs font-medium text-[#1a1a1a] dark:text-[#f0f0f0]">
                  Zero raw media retention
                </span>
                <span className="block text-[11px] text-[#666666] dark:text-[#9ca3af]">
                  Store numeric embeddings only
                </span>
              </div>
              <input
                type="checkbox"
                checked={settings.zeroRawMedia}
                onChange={(e) =>
                  onUpdateSettings({ ...settings, zeroRawMedia: e.target.checked })
                }
                className="h-4 w-4 accent-[#1793d1] shrink-0"
              />
            </label>

            <label className="flex min-h-[48px] items-center justify-between gap-4 py-2 cursor-pointer">
              <div>
                <span className="block text-xs font-medium text-[#1a1a1a] dark:text-[#f0f0f0]">
                  Log events locally
                </span>
                <span className="block text-[11px] text-[#666666] dark:text-[#9ca3af]">
                  Save outcomes in IndexedDB
                </span>
              </div>
              <input
                type="checkbox"
                checked={settings.autoLogHistory}
                onChange={(e) =>
                  onUpdateSettings({ ...settings, autoLogHistory: e.target.checked })
                }
                className="h-4 w-4 accent-[#1793d1] shrink-0"
              />
            </label>

            <div className="flex min-h-[48px] items-center justify-between gap-4 py-2">
              <span className="text-xs font-medium text-[#1a1a1a] dark:text-[#f0f0f0]">
                Theme
              </span>
              <button
                type="button"
                onClick={() =>
                  onUpdateSettings({
                    ...settings,
                    theme: settings.theme === 'light' ? 'dark' : 'light',
                  })
                }
                className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] whitespace-nowrap cursor-pointer"
              >
                {settings.theme === 'light' ? 'Dark Mode' : 'Light Mode'}
              </button>
            </div>
          </div>

          <dl className="mt-3 grid grid-cols-2 gap-2 border-t border-[#e5e5e5] pt-3 font-mono text-[11px] dark:border-[#2e3238]">
            <div>
              <dt className="text-[#666666] dark:text-[#9ca3af]">face_model</dt>
              <dd className="text-[#111111] dark:text-[#e6e6e6]">resnet-34 128d</dd>
            </div>
            <div>
              <dt className="text-[#666666] dark:text-[#9ca3af]">voice_model</dt>
              <dd className="text-[#111111] dark:text-[#e6e6e6]">mfcc+f0 60d</dd>
            </div>
          </dl>
        </section>

        {/* Passcode */}
        <section
          aria-labelledby="passcode-heading"
          className="border border-[#cfcfcf] bg-white p-4 dark:border-[#2e3238] dark:bg-[#202327]"
        >
          <h2 id="passcode-heading" className="pb-2.5 border-b border-[#e5e5e5] text-xs font-semibold uppercase tracking-wider text-[#333333] dark:border-[#2e3238] dark:text-[#d0d5dc]">
            Passcode Lock
          </h2>

          <form onSubmit={(e) => void handleSetPasscode(e)} className="mt-3 flex gap-2">
            <input
              type="password"
              inputMode="numeric"
              value={pinInput}
              onChange={(e) => setPinInput(e.target.value)}
              placeholder={settings.passcodeHash ? 'New passcode' : '4+ digit passcode'}
              aria-label="Local vault passcode"
              className="block flex-1 min-h-[36px] rounded-[2px] border border-[#c4c4c4] bg-white px-3 text-xs font-mono text-[#111111] placeholder:font-sans placeholder:text-[#777777] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
            />
            <button
              type="submit"
              className="min-h-[36px] rounded-[2px] bg-[#1793d1] px-3.5 text-xs font-medium text-white hover:bg-[#137cb1] whitespace-nowrap cursor-pointer"
            >
              {settings.passcodeHash ? 'Update' : 'Enable'}
            </button>
          </form>

          {settings.passcodeHash && (
            <div className="mt-2.5 flex gap-2">
              <button
                type="button"
                onClick={onLockNow}
                className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] cursor-pointer"
              >
                Lock now
              </button>
              <button
                type="button"
                onClick={handleRemovePasscode}
                className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#c92a2a] hover:bg-[#fff5f5] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#ff8787] cursor-pointer"
              >
                Remove
              </button>
            </div>
          )}

          {pinMessage && (
            <p className="mt-2 font-mono text-[11px] text-[#555555] dark:text-[#b5bcc5]">{pinMessage}</p>
          )}
        </section>

        {/* Backup & Install */}
        <section
          aria-labelledby="portable-vault-heading"
          className="border border-[#cfcfcf] bg-white p-4 dark:border-[#2e3238] dark:bg-[#202327]"
        >
          <h2 id="portable-vault-heading" className="pb-2.5 border-b border-[#e5e5e5] text-xs font-semibold uppercase tracking-wider text-[#333333] dark:border-[#2e3238] dark:text-[#d0d5dc]">
            Vault &amp; Offline Install
          </h2>

          <div className="mt-3">
            <PWAInstallButton />
          </div>

          <div className="mt-3 flex flex-wrap gap-2 border-t border-[#e5e5e5] pt-3 dark:border-[#2e3238]">
            <button
              type="button"
              onClick={() => void handleExportVault()}
              className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] whitespace-nowrap cursor-pointer"
            >
              Export JSON
            </button>
            <button
              type="button"
              onClick={() => importRef.current?.click()}
              className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] whitespace-nowrap cursor-pointer"
            >
              Import JSON
            </button>
            <input
              ref={importRef}
              type="file"
              accept="application/json,.json"
              onChange={(e) => void handleImportFile(e)}
              className="hidden"
              aria-hidden="true"
            />
            <button
              type="button"
              onClick={() => setConfirmWipe(true)}
              className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#c92a2a] hover:bg-[#fff5f5] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#ff8787] whitespace-nowrap cursor-pointer"
            >
              Wipe All
            </button>
          </div>

          {vaultMessage && (
            <p className="mt-2 font-mono text-[11px] text-[#555555] dark:text-[#b5bcc5]">{vaultMessage}</p>
          )}
        </section>
      </div>

      <ConfirmDialog
        open={confirmWipe}
        title="Wipe all local data?"
        description="Permanently delete every enrolled template, log entry, and passcode from this device."
        confirmLabel="Wipe"
        onCancel={() => setConfirmWipe(false)}
        onConfirm={() => {
          setConfirmWipe(false);
          void onWipeVault();
        }}
      />
    </div>
  );
}
