import { useState } from 'react';
import { usePWAInstall } from '../hooks/usePWAInstall';

export function PWAInstallButton() {
  const { isInstallable, isInstalled, isIOS, install } = usePWAInstall();
  const [showIOSGuide, setShowIOSGuide] = useState(false);

  if (isInstalled) {
    return (
      <p className="font-mono text-xs text-[#2b8a3e] dark:text-[#69db7c]">
        installed: standalone offline app
      </p>
    );
  }

  if (isInstallable) {
    return (
      <button
        type="button"
        onClick={() => void install()}
        className="inline-flex min-h-[36px] items-center rounded-[2px] bg-[#1793d1] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#137cb1] whitespace-nowrap shrink-0 cursor-pointer"
      >
        Install app
      </button>
    );
  }

  if (isIOS) {
    return (
      <>
        <button
          type="button"
          onClick={() => setShowIOSGuide(true)}
          className="inline-flex min-h-[36px] items-center rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3.5 py-1.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#e8e8e8] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] whitespace-nowrap shrink-0 cursor-pointer"
        >
          Add to Home Screen
        </button>

        {showIOSGuide && (
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="ios-install-title"
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4"
          >
            <div className="w-full max-w-sm border border-[#bdbdbd] bg-white p-5 dark:border-[#3a3f47] dark:bg-[#22252a]">
              <h3 id="ios-install-title" className="text-sm font-semibold text-[#111111] dark:text-[#f0f0f0]">
                Install on iPhone or iPad
              </h3>
              <ol className="mt-3 space-y-1.5 text-xs text-[#444444] dark:text-[#b5bcc5]">
                <li>1. Tap Share in Safari.</li>
                <li>2. Select Add to Home Screen.</li>
                <li>3. Launch offline from home screen.</li>
              </ol>
              <button
                type="button"
                onClick={() => setShowIOSGuide(false)}
                className="mt-4 w-full min-h-[36px] rounded-[2px] bg-[#1793d1] py-1.5 text-xs font-medium text-white hover:bg-[#137cb1] cursor-pointer"
              >
                Close
              </button>
            </div>
          </div>
        )}
      </>
    );
  }

  return (
    <p className="font-mono text-xs text-[#555555] dark:text-[#9ca3af]">
      offline cache active — install via browser menu
    </p>
  );
}
