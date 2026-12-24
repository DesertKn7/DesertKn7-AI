import type { BiometricProfile, RecognitionResult } from '../types/biometric';

export type AgentProviderId = 'gemini' | 'custom' | 'local';

export type AgentThinkingLevel = 'minimal' | 'low' | 'medium' | 'high';

export type AgentAction =
  | { type: 'add_identity'; name: string; role?: string; notes?: string }
  | { type: 'edit_identity'; target: string; newName?: string; newRole?: string; newNotes?: string }
  | { type: 'remove_identity'; target: string };

export interface AgentChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  timestamp: number;
  provider?: AgentProviderId;
  model?: string;
  actions?: AgentAction[];
  actionStatuses?: Array<'applied' | 'pending_confirm' | 'confirmed' | 'cancelled' | 'not_found'>;
  actionLabels?: string[];
  error?: boolean;
}

export interface AgentStatusResponse {
  geminiConfigured: boolean;
  customConfigured: boolean;
  customModel: string | null;
  defaultProvider: AgentProviderId;
  geminiModels: string[];
}

export const GEMINI_AGENT_MODELS = [
  { id: 'gemini-helium', label: 'Gemini Helium (default)' },
  { id: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash Lite' },
  { id: 'gemini-4-hydrogen', label: 'Gemini 4 Hydrogen' },
] as const;

export function findProfileByTarget(
  profiles: BiometricProfile[],
  target: string,
): BiometricProfile | undefined {
  const clean = target.trim().toLowerCase();
  if (!clean) return undefined;
  return (
    profiles.find((p) => p.id.toLowerCase() === clean) ??
    profiles.find((p) => p.name.toLowerCase() === clean) ??
    profiles.find((p) => p.name.toLowerCase().includes(clean))
  );
}

/**
 * Pure offline command interpreter used when the user selects Local Offline mode
 * or when the device is disconnected from any network.
 */
export function runLocalOfflineAgent(
  prompt: string,
  profiles: BiometricProfile[],
  history: RecognitionResult[] = [],
): { reply: string; actions: AgentAction[] } {
  const text = prompt.trim();
  const lower = text.toLowerCase();

  // Summarize recent checks
  if (/\b(summar(?:y|ize)|recent|history|checks?|log|events?)\b/.test(lower)) {
    if (history.length === 0) {
      return {
        reply: 'No recent recognition checks logged yet.',
        actions: [],
      };
    }
    const recent = history.slice(0, 10);
    const verified = recent.filter((h) => h.status === 'verified').length;
    const uncertain = recent.filter((h) => h.status === 'uncertain').length;
    const unknown = recent.filter((h) => h.status === 'unknown').length;
    const lines = recent.slice(0, 5).map((h) => {
      const time = new Date(h.timestamp).toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
      });
      return `- ${time} · ${h.modality} · ${h.status} · ${h.matchedName ?? 'unknown'} (${(h.score * 100).toFixed(1)}%)`;
    });
    return {
      reply: `Recent checks (${recent.length} of ${history.length}): ${verified} verified, ${uncertain} review, ${unknown} unknown.\n${lines.join('\n')}`,
      actions: [],
    };
  }

  // Add identity
  const addMatch = text.match(
    /^(?:add|create|new|enroll)\s+(?:an?\s+)?(?:identity|profile|person|user)?\s*(?:named\s+|called\s+)?["']?([^"',\n]+?)["']?(?:\s+(?:as|with role|role)\s+["']?([^"'\n]+?)["']?)?\s*$/i,
  );
  if (addMatch && addMatch[1] && !/^(list|all|me|help|note)/i.test(addMatch[1])) {
    const rawName = addMatch[1].trim().replace(/^(?:identity|profile|person|user)\s+/i, '');
    const role = addMatch[2]?.trim() || 'member';
    if (rawName) {
      return {
        reply: `Added identity "${rawName}" (${role}) to the local vault.`,
        actions: [{ type: 'add_identity', name: rawName, role }],
      };
    }
  }

  // Rename identity
  const renameMatch = text.match(
    /^rename\s+["']?(.+?)["']?\s+to\s+["']?(.+?)["']?\s*$/i,
  );
  if (renameMatch) {
    const target = renameMatch[1].trim();
    const newName = renameMatch[2].trim();
    const hit = findProfileByTarget(profiles, target);
    if (!hit) {
      return { reply: `No identity matching "${target}" found in the vault.`, actions: [] };
    }
    return {
      reply: `Renamed "${hit.name}" to "${newName}".`,
      actions: [{ type: 'edit_identity', target: hit.id, newName }],
    };
  }

  // Edit role
  const roleMatch = text.match(
    /^(?:set|change|update|edit)\s+(?:the\s+)?role\s+(?:of|for)\s+["']?(.+?)["']?\s+to\s+["']?(.+?)["']?\s*$/i,
  );
  if (roleMatch) {
    const target = roleMatch[1].trim();
    const newRole = roleMatch[2].trim();
    const hit = findProfileByTarget(profiles, target);
    if (!hit) {
      return { reply: `No identity matching "${target}" found.`, actions: [] };
    }
    return {
      reply: `Updated role for "${hit.name}" to "${newRole}".`,
      actions: [{ type: 'edit_identity', target: hit.id, newRole }],
    };
  }

  // Edit notes
  const noteMatch = text.match(
    /^(?:set|change|update|edit)\s+(?:the\s+)?notes?\s+(?:of|for)\s+["']?(.+?)["']?\s+to\s+["']?(.+?)["']?\s*$/i,
  );
  if (noteMatch) {
    const target = noteMatch[1].trim();
    const newNotes = noteMatch[2].trim();
    const hit = findProfileByTarget(profiles, target);
    if (!hit) {
      return { reply: `No identity matching "${target}" found.`, actions: [] };
    }
    return {
      reply: `Updated notes for "${hit.name}".`,
      actions: [{ type: 'edit_identity', target: hit.id, newNotes }],
    };
  }

  // Remove / delete identity
  const delMatch = text.match(
    /^(?:delete|remove|drop)\s+(?:the\s+)?(?:identity|profile|person|user)?\s*["']?(.+?)["']?\s*$/i,
  );
  if (delMatch) {
    const target = delMatch[1].trim();
    const hit = findProfileByTarget(profiles, target);
    if (!hit) {
      return { reply: `No identity matching "${target}" found.`, actions: [] };
    }
    return {
      reply: `Confirm removing "${hit.name}" and its local templates.`,
      actions: [{ type: 'remove_identity', target: hit.id }],
    };
  }

  // List identities
  if (/\b(list|show|who|count|profiles|identities|vault)\b/.test(lower)) {
    if (profiles.length === 0) {
      return {
        reply: 'The vault is empty. Say "add Sarah as admin" to create one.',
        actions: [],
      };
    }
    const lines = profiles.map(
      (p) =>
        `- ${p.name} (${p.role || 'member'}) · f:${p.faceSampleCount} v:${p.voiceSampleCount}`,
    );
    return {
      reply: `${profiles.length} identit${profiles.length === 1 ? 'y' : 'ies'} in vault:\n${lines.join('\n')}`,
      actions: [],
    };
  }

  return {
    reply:
      'Offline local agent ready. Try:\n- list identities\n- summarize recent checks\n- add Sara as engineer\n- rename Sara to Sara Lee\n- set role of Sara Lee to lead\n- set note for Sara Lee to lab access\n- delete Sara Lee',
    actions: [],
  };
}
