import { useState, type FormEvent } from 'react';
import { hashPasscode } from '../utils/vaultStorage';

interface LockScreenProps {
  expectedHash: string;
  onUnlock: () => void;
}

export function LockScreen({ expectedHash, onUnlock }: LockScreenProps) {
  const [pin, setPin] = useState('');
  const [error, setError] = useState('');
  const [checking, setChecking] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!pin.trim()) {
      setError('Passcode required.');
      return;
    }
    setChecking(true);
    setError('');
    try {
      const candidate = await hashPasscode(pin.trim());
      if (candidate === expectedHash) {
        setPin('');
        onUnlock();
      } else {
        setError('Invalid passcode.');
      }
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#f4f4f4] px-4 dark:bg-[#1a1c1f]">
      <div className="w-full max-w-xs border border-[#c8c8c8] bg-white p-6 dark:border-[#34383f] dark:bg-[#22252a]">
        <p className="font-mono text-xs text-[#666666] dark:text-[#9ca3af]">DesertKn7</p>
        <h1 className="mt-1 text-base font-semibold text-[#111111] dark:text-[#f0f0f0]">
          Vault locked
        </h1>
        <p className="mt-1 text-xs text-[#555555] dark:text-[#9ca3af]">
          Enter local passcode to continue.
        </p>

        <form onSubmit={(e) => void handleSubmit(e)} className="mt-5 space-y-3">
          <div>
            <label htmlFor="vault-pin" className="block text-xs font-medium text-[#333333] dark:text-[#d0d5dc]">
              Passcode
            </label>
            <input
              id="vault-pin"
              type="password"
              inputMode="numeric"
              autoFocus
              value={pin}
              onChange={(e) => setPin(e.target.value)}
              className="mt-1 block w-full min-h-[38px] rounded-[2px] border border-[#c4c4c4] bg-white px-3 text-sm font-mono text-[#111111] focus:border-[#1793d1] focus:outline-none dark:border-[#3d424a] dark:bg-[#141618] dark:text-[#f0f0f0]"
            />
          </div>

          {error && (
            <p role="alert" className="text-xs text-[#c92a2a] dark:text-[#f87171]">
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={checking}
            className="w-full min-h-[38px] rounded-[2px] bg-[#1793d1] py-1.5 text-xs font-medium text-white hover:bg-[#137cb1] disabled:opacity-60 cursor-pointer"
          >
            {checking ? 'Checking…' : 'Unlock'}
          </button>
        </form>
      </div>
    </div>
  );
}
