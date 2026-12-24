import {
  DEFAULT_PRIVACY_SETTINGS,
  type BiometricProfile,
  type PrivacySettings,
  type RecognitionResult,
} from '../types/biometric';

const DB_NAME = 'vektor_offline_vault_v2';
const DB_VERSION = 1;
const STORE_PROFILES = 'profiles';
const STORE_HISTORY = 'history';
const STORE_SETTINGS = 'settings';

const LS_PROFILES = 'vektor_profiles_v2';
const LS_HISTORY = 'vektor_history_v2';
const LS_SETTINGS = 'vektor_settings_v2';
const LS_SEEDED = 'vektor_seeded_v2';

let dbPromise: Promise<IDBDatabase | null> | null = null;

function openDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_PROFILES)) {
          db.createObjectStore(STORE_PROFILES, { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains(STORE_HISTORY)) {
          db.createObjectStore(STORE_HISTORY, { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains(STORE_SETTINGS)) {
          db.createObjectStore(STORE_SETTINGS);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

function readLocalJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function writeLocalJson<T>(key: string, value: T): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore quota failures gracefully
  }
}

export async function loadProfiles(): Promise<BiometricProfile[]> {
  const db = await openDb();
  if (db) {
    try {
      return await new Promise<BiometricProfile[]>((resolve, reject) => {
        const tx = db.transaction(STORE_PROFILES, 'readonly');
        const store = tx.objectStore(STORE_PROFILES);
        const req = store.getAll();
        req.onsuccess = () => {
          const rows = (req.result as BiometricProfile[]) ?? [];
          rows.sort((a, b) => b.updatedAt - a.updatedAt);
          resolve(rows);
        };
        req.onerror = () => reject(req.error);
      });
    } catch {
      // Fallback below
    }
  }
  const rows = readLocalJson<BiometricProfile[]>(LS_PROFILES, []);
  return rows.sort((a, b) => b.updatedAt - a.updatedAt);
}

export async function saveProfile(profile: BiometricProfile): Promise<void> {
  const db = await openDb();
  if (db) {
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE_PROFILES, 'readwrite');
        tx.objectStore(STORE_PROFILES).put(profile);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } catch {
      // Continue to localStorage mirror
    }
  }
  const existing = readLocalJson<BiometricProfile[]>(LS_PROFILES, []);
  const next = [profile, ...existing.filter((p) => p.id !== profile.id)];
  writeLocalJson(LS_PROFILES, next);
}

export async function deleteProfile(id: string): Promise<void> {
  const db = await openDb();
  if (db) {
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE_PROFILES, 'readwrite');
        tx.objectStore(STORE_PROFILES).delete(id);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } catch {
      // Continue
    }
  }
  const existing = readLocalJson<BiometricProfile[]>(LS_PROFILES, []);
  writeLocalJson(
    LS_PROFILES,
    existing.filter((p) => p.id !== id),
  );
}

export async function loadHistory(): Promise<RecognitionResult[]> {
  const db = await openDb();
  if (db) {
    try {
      return await new Promise<RecognitionResult[]>((resolve, reject) => {
        const tx = db.transaction(STORE_HISTORY, 'readonly');
        const req = tx.objectStore(STORE_HISTORY).getAll();
        req.onsuccess = () => {
          const rows = (req.result as RecognitionResult[]) ?? [];
          rows.sort((a, b) => b.timestamp - a.timestamp);
          resolve(rows.slice(0, 200));
        };
        req.onerror = () => reject(req.error);
      });
    } catch {
      // Fallback
    }
  }
  const rows = readLocalJson<RecognitionResult[]>(LS_HISTORY, []);
  return rows.sort((a, b) => b.timestamp - a.timestamp).slice(0, 200);
}

export async function appendHistory(entry: RecognitionResult): Promise<void> {
  const db = await openDb();
  if (db) {
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE_HISTORY, 'readwrite');
        tx.objectStore(STORE_HISTORY).put(entry);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } catch {
      // Continue
    }
  }
  const existing = readLocalJson<RecognitionResult[]>(LS_HISTORY, []);
  writeLocalJson(LS_HISTORY, [entry, ...existing].slice(0, 200));
}

export async function clearHistory(): Promise<void> {
  const db = await openDb();
  if (db) {
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE_HISTORY, 'readwrite');
        tx.objectStore(STORE_HISTORY).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } catch {
      // Continue
    }
  }
  writeLocalJson(LS_HISTORY, []);
}

export async function loadSettings(): Promise<PrivacySettings> {
  const db = await openDb();
  if (db) {
    try {
      const saved = await new Promise<PrivacySettings | undefined>((resolve, reject) => {
        const tx = db.transaction(STORE_SETTINGS, 'readonly');
        const req = tx.objectStore(STORE_SETTINGS).get('privacy');
        req.onsuccess = () => resolve(req.result as PrivacySettings | undefined);
        req.onerror = () => reject(req.error);
      });
      if (saved) {
        return { ...DEFAULT_PRIVACY_SETTINGS, ...saved };
      }
    } catch {
      // Fallback
    }
  }
  const saved = readLocalJson<Partial<PrivacySettings>>(LS_SETTINGS, {});
  return { ...DEFAULT_PRIVACY_SETTINGS, ...saved };
}

export async function saveSettings(settings: PrivacySettings): Promise<void> {
  const db = await openDb();
  if (db) {
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE_SETTINGS, 'readwrite');
        tx.objectStore(STORE_SETTINGS).put(settings, 'privacy');
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } catch {
      // Continue
    }
  }
  writeLocalJson(LS_SETTINGS, settings);
}

export function hasVaultBeenSeeded(): boolean {
  try {
    return localStorage.getItem(LS_SEEDED) === '1';
  } catch {
    return false;
  }
}

export function markVaultSeeded(): void {
  try {
    localStorage.setItem(LS_SEEDED, '1');
  } catch {
    // ignore
  }
}

export async function wipeAllLocalData(): Promise<void> {
  const db = await openDb();
  if (db) {
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction([STORE_PROFILES, STORE_HISTORY, STORE_SETTINGS], 'readwrite');
        tx.objectStore(STORE_PROFILES).clear();
        tx.objectStore(STORE_HISTORY).clear();
        tx.objectStore(STORE_SETTINGS).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } catch {
      // Continue
    }
  }
  try {
    localStorage.removeItem(LS_PROFILES);
    localStorage.removeItem(LS_HISTORY);
    localStorage.removeItem(LS_SETTINGS);
    localStorage.setItem(LS_SEEDED, '1'); // Keep wiped state across reload
  } catch {
    // ignore
  }
}

export interface VaultExportPayload {
  schema: 'vektor-offline-vault-v1';
  exportedAt: string;
  profiles: BiometricProfile[];
  history: RecognitionResult[];
  settings: PrivacySettings;
}

export async function exportVaultPayload(): Promise<VaultExportPayload> {
  const [profiles, history, settings] = await Promise.all([
    loadProfiles(),
    loadHistory(),
    loadSettings(),
  ]);
  return {
    schema: 'vektor-offline-vault-v1',
    exportedAt: new Date().toISOString(),
    profiles,
    history,
    settings,
  };
}

export async function importVaultPayload(raw: string): Promise<{ profilesCount: number; historyCount: number }> {
  const parsed = JSON.parse(raw) as Partial<VaultExportPayload>;
  if (parsed.schema !== 'vektor-offline-vault-v1' || !Array.isArray(parsed.profiles)) {
    throw new Error('Invalid vault backup file format.');
  }

  let profilesCount = 0;
  for (const profile of parsed.profiles) {
    if (!profile || typeof profile.id !== 'string' || typeof profile.name !== 'string' || !profile.name.trim()) continue;
    await saveProfile(profile);
    profilesCount += 1;
  }
  let historyCount = 0;
  if (Array.isArray(parsed.history)) {
    for (const entry of parsed.history.slice(0, 200)) {
      if (!entry || typeof entry.id !== 'string') continue;
      await appendHistory(entry);
      historyCount += 1;
    }
  }
  if (parsed.settings && typeof parsed.settings === 'object') {
    await saveSettings({ ...DEFAULT_PRIVACY_SETTINGS, ...parsed.settings });
  }
  markVaultSeeded();
  return { profilesCount, historyCount };
}

export async function hashPasscode(pin: string): Promise<string> {
  const data = new TextEncoder().encode(`vektor_local_salt::${pin}`);
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const digest = await crypto.subtle.digest('SHA-256', data);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  }
  // Minimal fallback hash for non-secure contexts
  let h = 5381;
  for (let i = 0; i < data.length; i++) {
    h = (h * 33) ^ data[i];
  }
  return (h >>> 0).toString(16);
}

export function estimateVaultBytes(
  profiles: BiometricProfile[],
  history: RecognitionResult[],
): number {
  try {
    return new Blob([JSON.stringify({ profiles, history })]).size;
  } catch {
    return JSON.stringify({ profiles, history }).length;
  }
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
