import { useCallback, useEffect, useRef, useState } from 'react';
import { AgentView } from './components/AgentView';
import { EnrollModal } from './components/EnrollModal';
import { HistoryView } from './components/HistoryView';
import { LockScreen } from './components/LockScreen';
import { PrivacyView } from './components/PrivacyView';
import { ProfilesView } from './components/ProfilesView';
import { RecognizeView } from './components/RecognizeView';
import { TopNav } from './components/TopNav';
import { useOnlineStatus } from './hooks/useOnlineStatus';
import {
  DEFAULT_PRIVACY_SETTINGS,
  type AppView,
  type BiometricProfile,
  type PrivacySettings,
  type RecognitionResult,
} from './types/biometric';
import {
  appendHistory,
  clearHistory,
  deleteProfile,
  loadHistory,
  loadProfiles,
  loadSettings,
  saveProfile,
  saveSettings,
  wipeAllLocalData,
} from './utils/vaultStorage';

export default function App() {
  const isOnline = useOnlineStatus();
  const [activeView, setActiveView] = useState<AppView>('recognize');
  const [profiles, setProfiles] = useState<BiometricProfile[]>([]);
  const [history, setHistory] = useState<RecognitionResult[]>([]);
  const [settings, setSettings] = useState<PrivacySettings>(DEFAULT_PRIVACY_SETTINGS);
  const [booted, setBooted] = useState(false);
  const [locked, setLocked] = useState(false);

  // Enroll modal state
  const [enrollOpen, setEnrollOpen] = useState(false);
  const [enrollTarget, setEnrollTarget] = useState<BiometricProfile | null>(null);
  const profilesRef = useRef<BiometricProfile[]>(profiles);
  useEffect(() => {
    profilesRef.current = profiles;
  }, [profiles]);

  const hydrateFromVault = useCallback(async () => {
    const [loadedSettings, loadedHistory, loadedProfiles] = await Promise.all([
      loadSettings(),
      loadHistory(),
      loadProfiles(),
    ]);
    setSettings(loadedSettings);
    setHistory(loadedHistory);

    const legacySeeded = loadedProfiles.filter((p) => p.id.startsWith('seed_'));
    if (legacySeeded.length > 0) {
      await Promise.all(legacySeeded.map((p) => deleteProfile(p.id)));
      setProfiles(loadedProfiles.filter((p) => !p.id.startsWith('seed_')));
    } else {
      setProfiles(loadedProfiles);
    }
    return loadedSettings;
  }, []);

  useEffect(() => {
    let active = true;
    void (async () => {
      const loaded = await hydrateFromVault();
      if (!active) return;
      if (loaded.passcodeHash) {
        setLocked(true);
      }
      setBooted(true);
    })();
    return () => {
      active = false;
    };
  }, [hydrateFromVault]);

  // Keyboard navigation shortcuts (1-5 views, ignored while typing)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (locked || enrollOpen) return;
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
      if (e.key === '1') setActiveView('recognize');
      else if (e.key === '2') setActiveView('profiles');
      else if (e.key === '3') setActiveView('agent');
      else if (e.key === '4') setActiveView('history');
      else if (e.key === '5') setActiveView('privacy');
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [locked, enrollOpen]);

  // Sync Tailwind v4 dark class & browser theme-color meta tag
  useEffect(() => {
    const root = document.documentElement;
    if (settings.theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute('content', settings.theme === 'dark' ? '#141618' : '#e9e9e9');
    }
  }, [settings.theme]);

  const handleUpdateSettings = useCallback((next: PrivacySettings) => {
    setSettings(next);
    void saveSettings(next);
  }, []);

  const handleRecordResult = useCallback(
    (entry: RecognitionResult) => {
      if (!settings.autoLogHistory) return;
      setHistory((prev) => [entry, ...prev].slice(0, 200));
      void appendHistory(entry);
    },
    [settings.autoLogHistory],
  );

  const handleSaveProfile = useCallback(async (profile: BiometricProfile) => {
    await saveProfile(profile);
    profilesRef.current = [profile, ...profilesRef.current.filter((p) => p.id !== profile.id)];
    setProfiles(profilesRef.current);
  }, []);

  const handleQuickCreateIdentity = useCallback(
    async (name: string, role?: string, notes?: string): Promise<BiometricProfile> => {
      const now = Date.now();
      const profile: BiometricProfile = {
        id: `prof_${now}_${Math.random().toString(36).slice(2, 6)}`,
        name: name.trim(),
        role: role?.trim() || 'member',
        notes: notes?.trim() || undefined,
        createdAt: now,
        updatedAt: now,
        faceEmbedding: null,
        faceSampleCount: 0,
        faceSamples: [],
        voiceEmbedding: null,
        voiceSampleCount: 0,
        voiceSamples: [],
      };
      await saveProfile(profile);
      profilesRef.current = [profile, ...profilesRef.current];
      setProfiles(profilesRef.current);
      return profile;
    },
    [],
  );

  const handleEditIdentityMetadata = useCallback(
    async (id: string, patch: { name?: string; role?: string; notes?: string }) => {
      const existing = profilesRef.current.find((p) => p.id === id);
      if (!existing) return;
      const updated: BiometricProfile = {
        ...existing,
        name: patch.name?.trim() || existing.name,
        role: patch.role !== undefined ? patch.role.trim() || 'member' : existing.role,
        notes: patch.notes !== undefined ? patch.notes.trim() || undefined : existing.notes,
        updatedAt: Date.now(),
      };
      await saveProfile(updated);
      profilesRef.current = [updated, ...profilesRef.current.filter((p) => p.id !== id)];
      setProfiles(profilesRef.current);
    },
    [],
  );

  const handleDeleteProfile = useCallback((id: string) => {
    profilesRef.current = profilesRef.current.filter((p) => p.id !== id);
    setProfiles(profilesRef.current);
    void deleteProfile(id);
  }, []);

  const handleClearHistory = useCallback(() => {
    setHistory([]);
    void clearHistory();
  }, []);

  const handleWipeVault = useCallback(async () => {
    await wipeAllLocalData();
    profilesRef.current = [];
    setProfiles([]);
    setHistory([]);
    setSettings(DEFAULT_PRIVACY_SETTINGS);
    setLocked(false);
  }, []);

  const openNewEnrollment = () => {
    setEnrollTarget(null);
    setEnrollOpen(true);
  };

  const openAddSample = (profile: BiometricProfile) => {
    setEnrollTarget(profile);
    setEnrollOpen(true);
  };

  if (!booted) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#f4f4f4] font-mono text-xs text-[#555555] dark:bg-[#1a1c1f] dark:text-[#9ca3af]">
        loading vault…
      </div>
    );
  }

  if (locked && settings.passcodeHash) {
    return (
      <LockScreen
        expectedHash={settings.passcodeHash}
        onUnlock={() => setLocked(false)}
      />
    );
  }

  return (
    <div className="min-h-screen bg-[#f4f4f4] text-[#1a1a1a] dark:bg-[#1a1c1f] dark:text-[#e6e6e6]">
      <TopNav
        activeView={activeView}
        onSelectView={setActiveView}
        onOpenEnroll={() => openNewEnrollment()}
      />

      <main
        className={
          activeView === 'recognize'
            ? 'w-full px-3 pb-16 pt-3 sm:px-4 md:pb-3 md:pt-3'
            : 'mx-auto max-w-[1280px] px-4 pb-20 pt-4 sm:px-6 md:pb-8 md:pt-5'
        }
      >
        {activeView === 'recognize' && (
          <RecognizeView
            profiles={profiles}
            history={history}
            settings={settings}
            isOnline={isOnline}
            onResult={handleRecordResult}
            onNavigateProfiles={() => setActiveView('profiles')}
            onNavigateHistory={() => setActiveView('history')}
            onQuickEnroll={openNewEnrollment}
            onSaveProfile={handleSaveProfile}
          />
        )}

        {activeView === 'profiles' && (
          <ProfilesView
            profiles={profiles}
            onEnrollNew={() => openNewEnrollment()}
            onQuickCreate={async (name, role) => {
              await handleQuickCreateIdentity(name, role);
            }}
            onEditProfile={openAddSample}
            onDeleteProfile={handleDeleteProfile}
          />
        )}

        {activeView === 'agent' && (
          <AgentView
            profiles={profiles}
            history={history}
            settings={settings}
            isOnline={isOnline}
            onUpdateSettings={handleUpdateSettings}
            onAddIdentity={handleQuickCreateIdentity}
            onEditIdentity={handleEditIdentityMetadata}
            onRemoveIdentity={handleDeleteProfile}
            onNavigateProfiles={() => setActiveView('profiles')}
          />
        )}

        {activeView === 'history' && (
          <HistoryView
            history={history}
            onClearHistory={handleClearHistory}
          />
        )}

        {activeView === 'privacy' && (
          <PrivacyView
            settings={settings}
            profiles={profiles}
            history={history}
            isOnline={isOnline}
            onUpdateSettings={handleUpdateSettings}
            onVaultImported={async () => {
              await hydrateFromVault();
            }}
            onWipeVault={handleWipeVault}
            onLockNow={() => setLocked(true)}
          />
        )}
      </main>

      {/* Subtle offline notification bar when device is disconnected */}
      {!isOnline && (
        <div
          role="status"
          className="fixed bottom-20 left-4 right-4 z-40 mx-auto max-w-sm rounded-[2px] border border-[#34383f] bg-[#141618] px-3.5 py-2 text-center font-mono text-xs text-white md:bottom-5 md:left-5 md:right-auto md:text-left"
        >
          offline — local face and voice models active
        </div>
      )}

      <EnrollModal
        open={enrollOpen}
        existingProfile={enrollTarget}
        settings={settings}
        onClose={() => setEnrollOpen(false)}
        onSaveProfile={handleSaveProfile}
      />
    </div>
  );
}
