import type { AppView } from '../types/biometric';

interface TopNavProps {
  activeView: AppView;
  onSelectView: (view: AppView) => void;
  onOpenEnroll: () => void;
}

const NAV_ITEMS: { id: AppView; label: string; keyHint: string }[] = [
  { id: 'recognize', label: 'Recognize', keyHint: '1' },
  { id: 'profiles', label: 'Profiles', keyHint: '2' },
  { id: 'agent', label: 'Agent', keyHint: '3' },
  { id: 'history', label: 'History', keyHint: '4' },
  { id: 'privacy', label: 'Privacy', keyHint: '5' },
];

export function TopNav({ activeView, onSelectView, onOpenEnroll }: TopNavProps) {
  return (
    <>
      <header className="sticky top-0 z-30 border-b border-[#cfcfcf] bg-[#e9e9e9] dark:border-[#2e3238] dark:bg-[#141618]">
        <div className="mx-auto flex h-11 max-w-[1280px] items-center justify-between gap-8 px-4 sm:px-6">
          <button
            type="button"
            onClick={() => onSelectView('recognize')}
            className="font-mono text-sm font-semibold tracking-tight text-[#111111] dark:text-[#f0f0f0] whitespace-nowrap shrink-0 cursor-pointer"
          >
            DesertKn7
          </button>

          <nav aria-label="Primary navigation" className="hidden md:flex h-full items-center gap-6">
            {NAV_ITEMS.map((item) => {
              const isActive = activeView === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectView(item.id)}
                  aria-current={isActive ? 'page' : undefined}
                  title={`Shortcut: ${item.keyHint}`}
                  className={`relative flex h-full items-center text-[13px] font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    isActive
                      ? 'text-[#111111] dark:text-white'
                      : 'text-[#555555] hover:text-[#111111] dark:text-[#9ca3af] dark:hover:text-[#f0f0f0]'
                  }`}
                >
                  {item.label}
                  {isActive && (
                    <span
                      aria-hidden="true"
                      className="absolute inset-x-0 bottom-0 h-[2px] bg-[#1793d1]"
                    />
                  )}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={onOpenEnroll}
              className="inline-flex min-h-[30px] items-center rounded-[2px] bg-[#1793d1] px-3 py-1 text-xs font-medium text-white transition-colors hover:bg-[#137cb1] whitespace-nowrap shrink-0 cursor-pointer"
            >
              Enroll
            </button>
          </div>
        </div>
      </header>

      <nav
        aria-label="Mobile navigation"
        className="fixed bottom-0 left-0 right-0 z-30 border-t border-[#cfcfcf] bg-[#e9e9e9] pb-safe md:hidden dark:border-[#2e3238] dark:bg-[#141618]"
      >
        <div className="grid h-[50px] grid-cols-5 items-center">
          {NAV_ITEMS.map((item) => {
            const isActive = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectView(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`relative flex min-h-[44px] items-center justify-center text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  isActive
                    ? 'text-[#1793d1]'
                    : 'text-[#555555] hover:text-[#111111] dark:text-[#9ca3af] dark:hover:text-[#f0f0f0]'
                }`}
              >
                {isActive && (
                  <span aria-hidden="true" className="absolute inset-x-3 top-0 h-[2px] bg-[#1793d1]" />
                )}
                {item.label}
              </button>
            );
          })}
        </div>
      </nav>
    </>
  );
}
