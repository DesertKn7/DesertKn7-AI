import { useMemo, useState, type FormEvent } from 'react';
import type { BiometricProfile } from '../types/biometric';
import { ConfirmDialog } from './ConfirmDialog';

interface ProfilesViewProps {
  profiles: BiometricProfile[];
  onEnrollNew: () => void;
  onQuickCreate: (name: string, role: string) => Promise<void>;
  onEditProfile: (profile: BiometricProfile) => void;
  onDeleteProfile: (id: string) => void;
}

type ModalityFilter = 'all' | 'dual' | 'face' | 'voice' | 'empty';

export function ProfilesView({
  profiles,
  onEnrollNew,
  onQuickCreate,
  onEditProfile,
  onDeleteProfile,
}: ProfilesViewProps) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<ModalityFilter>('all');
  const [quickName, setQuickName] = useState('');
  const [quickRole, setQuickRole] = useState('');
  const [creating, setCreating] = useState(false);
  const [pendingDelete, setPendingDelete] = useState<BiometricProfile | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return profiles.filter((p) => {
      if (
        q &&
        !p.name.toLowerCase().includes(q) &&
        !p.role.toLowerCase().includes(q) &&
        !(p.notes ?? '').toLowerCase().includes(q)
      ) {
        return false;
      }
      const hasFace = Boolean(p.faceEmbedding);
      const hasVoice = Boolean(p.voiceEmbedding);
      if (filter === 'dual') return hasFace && hasVoice;
      if (filter === 'face') return hasFace;
      if (filter === 'voice') return hasVoice;
      if (filter === 'empty') return !hasFace && !hasVoice;
      return true;
    });
  }, [profiles, query, filter]);

  const initials = (name: string) =>
    name
      .split(/\s+/)
      .slice(0, 2)
      .map((s) => s[0]?.toUpperCase() ?? '')
      .join('');

  const handleQuickAdd = async (e: FormEvent) => {
    e.preventDefault();
    const clean = quickName.trim();
    if (!clean) return;
    setCreating(true);
    try {
      await onQuickCreate(clean, quickRole.trim() || 'member');
      setQuickName('');
      setQuickRole('');
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 border-b border-[#d4d4d4] pb-3 sm:flex-row sm:items-center sm:justify-between dark:border-[#2e3238]">
        <div>
          <h1 className="text-base font-semibold text-[#111111] dark:text-[#f0f0f0]">
            Identities
          </h1>
          <p className="mt-0.5 font-mono text-xs text-[#666666] dark:text-[#9ca3af]">
            {profiles.length} local identit{profiles.length === 1 ? 'y' : 'ies'} · unlimited
          </p>
        </div>

        <button
          type="button"
          onClick={onEnrollNew}
          className="min-h-[34px] self-start sm:self-auto rounded-[2px] bg-[#1793d1] px-3.5 text-xs font-medium text-white hover:bg-[#137cb1] whitespace-nowrap cursor-pointer"
        >
          Add with Biometrics
        </button>
      </div>

      {/* Fast unlimited quick-add bar */}
      <form
        onSubmit={(e) => void handleQuickAdd(e)}
        className="flex flex-col gap-2 border border-[#cfcfcf] bg-white p-2.5 sm:flex-row sm:items-center dark:border-[#2e3238] dark:bg-[#202327]"
      >
        <input
          type="text"
          value={quickName}
          onChange={(e) => setQuickName(e.target.value)}
          placeholder="Quick add identity name"
          aria-label="Quick add identity name"
          className="min-h-[34px] flex-1 rounded-[2px] border border-[#c4c4c4] bg-white px-2.5 text-xs text-[#111111] placeholder:text-[#777777] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
        />
        <input
          type="text"
          value={quickRole}
          onChange={(e) => setQuickRole(e.target.value)}
          placeholder="Role (optional)"
          aria-label="Quick add identity role"
          className="min-h-[34px] sm:w-44 rounded-[2px] border border-[#c4c4c4] bg-white px-2.5 text-xs text-[#111111] placeholder:text-[#777777] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
        />
        <button
          type="submit"
          disabled={creating || !quickName.trim()}
          className="min-h-[34px] rounded-[2px] border border-[#1793d1] bg-[#1793d1] px-4 text-xs font-medium text-white hover:bg-[#137cb1] disabled:opacity-50 whitespace-nowrap cursor-pointer"
        >
          {creating ? 'Adding…' : 'Add Identity'}
        </button>
      </form>

      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter by name, role, or notes"
          aria-label="Search enrolled identities"
          className="block w-full min-h-[34px] sm:max-w-xs rounded-[2px] border border-[#c4c4c4] bg-white px-3 text-xs text-[#111111] placeholder:text-[#777777] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
        />

        <div
          role="group"
          aria-label="Filter profiles by modality"
          className="inline-flex flex-wrap items-center border border-[#c4c4c4] bg-white self-start sm:self-auto dark:border-[#34383f] dark:bg-[#141618]"
        >
          {(
            [
              { id: 'all', label: 'All' },
              { id: 'dual', label: 'Dual' },
              { id: 'face', label: 'Face' },
              { id: 'voice', label: 'Voice' },
              { id: 'empty', label: 'No Sample' },
            ] as const
          ).map((item, idx) => (
            <button
              key={item.id}
              type="button"
              aria-pressed={filter === item.id}
              onClick={() => setFilter(item.id)}
              className={`min-h-[32px] px-2.5 text-xs font-medium whitespace-nowrap cursor-pointer ${
                idx > 0 ? 'border-l border-[#c4c4c4] dark:border-[#34383f]' : ''
              } ${
                filter === item.id
                  ? 'bg-[#1793d1] text-white'
                  : 'text-[#333333] hover:bg-[#eeeeee] dark:text-[#d0d5dc] dark:hover:bg-[#24272c]'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <div className="border border-[#cfcfcf] bg-white dark:border-[#2e3238] dark:bg-[#202327]">
        {filtered.length === 0 ? (
          <div className="px-5 py-10 text-center">
            <p className="font-mono text-xs text-[#555555] dark:text-[#9ca3af]">
              {profiles.length === 0 ? 'no identities yet — add one above or use the AI agent' : 'no matching identities'}
            </p>
            {profiles.length === 0 && (
              <button
                type="button"
                onClick={onEnrollNew}
                className="mt-4 min-h-[34px] rounded-[2px] bg-[#1793d1] px-3.5 text-xs font-medium text-white hover:bg-[#137cb1] cursor-pointer"
              >
                Add first identity
              </button>
            )}
          </div>
        ) : (
          <ul className="divide-y divide-[#e5e5e5] dark:divide-[#2e3238]">
            {filtered.map((profile) => {
              const hasFace = Boolean(profile.faceEmbedding);
              const hasVoice = Boolean(profile.voiceEmbedding);
              return (
                <li
                  key={profile.id}
                  className="flex flex-col gap-3 p-3.5 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    {profile.avatarDataUrl ? (
                      <img
                        src={profile.avatarDataUrl}
                        alt={profile.name}
                        referrerPolicy="no-referrer"
                        className="h-10 w-10 shrink-0 object-cover bg-[#e5e5e5] dark:bg-[#2e3238]"
                      />
                    ) : (
                      <div className="flex h-10 w-10 shrink-0 items-center justify-center bg-[#e5e5e5] font-mono text-xs font-medium text-[#333333] dark:bg-[#2e3238] dark:text-[#d0d5dc]">
                        {initials(profile.name)}
                      </div>
                    )}

                    <div className="min-w-0">
                      <p className="text-sm font-medium text-[#111111] dark:text-[#f0f0f0] truncate">
                        {profile.name}
                      </p>
                      <p className="font-mono text-[11px] text-[#666666] dark:text-[#9ca3af] truncate">
                        {profile.role || 'member'} · {profile.faceEmbedding?.length === 128 ? 'nn:128d' : profile.faceEmbedding ? 'legacy' : 'no-face'} · f:{hasFace ? `${profile.faceSampleCount}` : '0'} · v:{hasVoice ? `${profile.voiceSampleCount}` : '0'}
                        {profile.notes ? ` · ${profile.notes}` : ''}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => onEditProfile(profile)}
                      className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] dark:hover:bg-[#353a42] whitespace-nowrap cursor-pointer"
                    >
                      Edit / Samples
                    </button>
                    <button
                      type="button"
                      onClick={() => setPendingDelete(profile)}
                      aria-label={`Delete identity ${profile.name}`}
                      className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#c92a2a] hover:bg-[#fff5f5] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#ff8787] dark:hover:bg-[#3b2022] whitespace-nowrap cursor-pointer"
                    >
                      Remove
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <ConfirmDialog
        open={Boolean(pendingDelete)}
        title="Remove identity?"
        description={`Remove ${pendingDelete?.name ?? 'this identity'} and its local templates from this device.`}
        confirmLabel="Remove"
        onCancel={() => setPendingDelete(null)}
        onConfirm={() => {
          if (pendingDelete) {
            onDeleteProfile(pendingDelete.id);
            setPendingDelete(null);
          }
        }}
      />
    </div>
  );
}
