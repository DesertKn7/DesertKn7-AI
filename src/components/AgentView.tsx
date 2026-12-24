import { useEffect, useRef, useState, type FormEvent } from 'react';
import type { BiometricProfile, PrivacySettings, RecognitionResult } from '../types/biometric';
import {
  findProfileByTarget,
  GEMINI_AGENT_MODELS,
  runLocalOfflineAgent,
  type AgentAction,
  type AgentChatMessage,
  type AgentProviderId,
  type AgentStatusResponse,
  type AgentThinkingLevel,
} from '../utils/agentEngine';

interface AgentViewProps {
  profiles: BiometricProfile[];
  history: RecognitionResult[];
  settings: PrivacySettings;
  isOnline: boolean;
  onUpdateSettings: (next: PrivacySettings) => void;
  onAddIdentity: (name: string, role?: string, notes?: string) => Promise<BiometricProfile>;
  onEditIdentity: (
    id: string,
    patch: { name?: string; role?: string; notes?: string },
  ) => Promise<void>;
  onRemoveIdentity: (id: string) => void;
  onNavigateProfiles: () => void;
}

const AGENT_CHAT_STORAGE_KEY = 'vektor_agent_chat_v1';

function createWelcomeMessage(provider: AgentProviderId, model: string): AgentChatMessage {
  return {
    id: 'welcome',
    role: 'assistant',
    text: 'Agent ready. Ask me to add, edit, rename, list, or remove identities in your vault, or ask about recent recognition checks.',
    timestamp: Date.now(),
    provider,
    model,
  };
}

function loadSavedMessages(provider: AgentProviderId, model: string): AgentChatMessage[] {
  try {
    const raw = sessionStorage.getItem(AGENT_CHAT_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as AgentChatMessage[];
      if (Array.isArray(parsed) && parsed.length > 0) return parsed.slice(-40);
    }
  } catch {
    // Ignore storage failures
  }
  return [createWelcomeMessage(provider, model)];
}

export function AgentView({
  profiles,
  history,
  settings,
  isOnline,
  onUpdateSettings,
  onAddIdentity,
  onEditIdentity,
  onRemoveIdentity,
  onNavigateProfiles,
}: AgentViewProps) {
  const provider: AgentProviderId = settings.agentProvider ?? 'gemini';
  const model = settings.agentModel ?? 'gemini-helium';
  const rawThinking: AgentThinkingLevel = settings.agentThinkingLevel ?? 'low';
  const thinkingLevel: AgentThinkingLevel =
    model === 'gemini-4-hydrogen' && rawThinking === 'minimal' ? 'low' : rawThinking;

  const [status, setStatus] = useState<AgentStatusResponse | null>(null);
  const [messages, setMessages] = useState<AgentChatMessage[]>(() =>
    loadSavedMessages(provider, model),
  );
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const res = await fetch('/api/agent/status');
        if (!res.ok) return;
        const data = (await res.json()) as AgentStatusResponse;
        if (active) setStatus(data);
      } catch {
        // Offline or static preview
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages.length, sending]);

  useEffect(() => {
    try {
      sessionStorage.setItem(AGENT_CHAT_STORAGE_KEY, JSON.stringify(messages.slice(-40)));
    } catch {
      // Ignore storage quota errors
    }
  }, [messages]);

  const setProvider = (nextProvider: AgentProviderId) => {
    onUpdateSettings({ ...settings, agentProvider: nextProvider });
  };

  const setModel = (nextModel: string) => {
    const nextThinking =
      nextModel === 'gemini-4-hydrogen' && rawThinking === 'minimal' ? 'low' : rawThinking;
    onUpdateSettings({ ...settings, agentModel: nextModel, agentThinkingLevel: nextThinking });
  };

  const setThinking = (nextThinking: AgentThinkingLevel) => {
    onUpdateSettings({ ...settings, agentThinkingLevel: nextThinking });
  };

  const handleClearChat = () => {
    const next = [createWelcomeMessage(provider, model)];
    setMessages(next);
    try {
      sessionStorage.removeItem(AGENT_CHAT_STORAGE_KEY);
    } catch {
      // ignore
    }
  };

  const applyActions = async (
    actions: AgentAction[],
  ): Promise<{
    statuses: Array<'applied' | 'pending_confirm' | 'not_found'>;
    labels: string[];
  }> => {
    const statuses: Array<'applied' | 'pending_confirm' | 'not_found'> = [];
    const labels: string[] = [];
    // Maintain a live working copy so chained actions (e.g. add + edit) see earlier steps immediately
    let workingProfiles = [...profiles];
    for (const action of actions) {
      if (action.type === 'add_identity') {
        const created = await onAddIdentity(action.name, action.role, action.notes);
        workingProfiles = [created, ...workingProfiles];
        statuses.push('applied');
        labels.push(`added: ${action.name}${action.role ? ` (${action.role})` : ''}`);
      } else if (action.type === 'edit_identity') {
        const match = findProfileByTarget(workingProfiles, action.target);
        if (!match) {
          statuses.push('not_found');
          labels.push(`edit: ${action.target}`);
        } else {
          await onEditIdentity(match.id, {
            name: action.newName,
            role: action.newRole,
            notes: action.newNotes,
          });
          workingProfiles = workingProfiles.map((p) =>
            p.id === match.id
              ? {
                  ...p,
                  name: action.newName?.trim() || p.name,
                  role: action.newRole !== undefined ? action.newRole.trim() || 'member' : p.role,
                  notes: action.newNotes !== undefined ? action.newNotes.trim() || undefined : p.notes,
                }
              : p,
          );
          statuses.push('applied');
          labels.push(
            `edited: ${match.name}${action.newName ? ` -> ${action.newName}` : ''}${action.newRole ? ` [${action.newRole}]` : ''}`,
          );
        }
      } else if (action.type === 'remove_identity') {
        const match = findProfileByTarget(workingProfiles, action.target);
        statuses.push(match ? 'pending_confirm' : 'not_found');
        labels.push(`remove: ${match?.name ?? action.target}`);
      }
    }
    return { statuses, labels };
  };

  const handleConfirmRemove = (messageId: string, actionIndex: number, target: string) => {
    const match = findProfileByTarget(profiles, target);
    if (match) {
      onRemoveIdentity(match.id);
    }
    setMessages((prev) =>
      prev.map((m) => {
        if (m.id !== messageId || !m.actionStatuses) return m;
        const nextStatuses = [...m.actionStatuses];
        nextStatuses[actionIndex] = match ? 'confirmed' : 'not_found';
        return { ...m, actionStatuses: nextStatuses };
      }),
    );
  };

  const handleCancelRemove = (messageId: string, actionIndex: number) => {
    setMessages((prev) =>
      prev.map((m) => {
        if (m.id !== messageId || !m.actionStatuses) return m;
        const nextStatuses = [...m.actionStatuses];
        nextStatuses[actionIndex] = 'cancelled';
        return { ...m, actionStatuses: nextStatuses };
      }),
    );
  };

  const sendPrompt = async (rawText: string) => {
    const text = rawText.trim();
    if (!text || sending) return;
    setInput('');

    const userMsg: AgentChatMessage = {
      id: `u_${Date.now()}`,
      role: 'user',
      text,
      timestamp: Date.now(),
    };

    const nextHistory = [...messages, userMsg];
    setMessages(nextHistory);
    setSending(true);

    try {
      if (provider === 'local' || !isOnline) {
        const local = runLocalOfflineAgent(text, profiles, history);
        const applied = await applyActions(local.actions);
        setMessages((prev) => [
          ...prev,
          {
            id: `a_${Date.now()}`,
            role: 'assistant',
            text: local.reply,
            timestamp: Date.now(),
            provider: 'local',
            model: 'offline-rules',
            actions: local.actions,
            actionStatuses: applied.statuses,
            actionLabels: applied.labels,
          },
        ]);
        return;
      }

      const recentSummary = history
        .slice(0, 8)
        .map(
          (h) =>
            `${new Date(h.timestamp).toLocaleTimeString()} ${h.modality} ${h.status} ${h.matchedName ?? 'unknown'} (${Math.round(h.score * 100)}%)`,
        )
        .join('\n');

      const res = await fetch('/api/agent/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          provider,
          model,
          thinkingLevel,
          messages: nextHistory
            .filter((m) => m.id !== 'welcome' && !m.error)
            .slice(-14)
            .map((m) => ({ role: m.role, text: m.text })),
          profiles: profiles.map((p) => ({
            id: p.id,
            name: p.name,
            role: p.role,
            notes: p.notes ?? '',
            faceSampleCount: p.faceSampleCount,
            voiceSampleCount: p.voiceSampleCount,
            engine: p.faceEmbedding?.length === 128 ? 'nn:128d' : p.faceEmbedding ? 'legacy' : 'none',
          })),
          recentSummary,
        }),
      });

      const data = (await res.json().catch(() => ({}))) as {
        reply?: string;
        actions?: AgentAction[];
        provider?: AgentProviderId;
        model?: string;
        error?: string;
      };

      if (!res.ok) {
        setMessages((prev) => [
          ...prev,
          {
            id: `e_${Date.now()}`,
            role: 'assistant',
            text: data.error || `Agent request failed (${res.status}).`,
            timestamp: Date.now(),
            provider,
            model,
            error: true,
          },
        ]);
        return;
      }

      const actions = Array.isArray(data.actions) ? data.actions : [];
      const applied = await applyActions(actions);
      setMessages((prev) => [
        ...prev,
        {
          id: `a_${Date.now()}`,
          role: 'assistant',
          text: data.reply || 'Done.',
          timestamp: Date.now(),
          provider: data.provider ?? provider,
          model: data.model ?? model,
          actions,
          actionStatuses: applied.statuses,
          actionLabels: applied.labels,
        },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          id: `e_${Date.now()}`,
          role: 'assistant',
          text: 'Could not reach the server agent endpoint. Switch to Local Offline mode or check your connection.',
          timestamp: Date.now(),
          provider,
          model,
          error: true,
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void sendPrompt(input);
  };

  const statusTag =
    provider === 'local' || !isOnline
      ? 'local · offline-rules'
      : provider === 'custom'
        ? `custom · ${status?.customConfigured ? status.customModel ?? 'configured' : 'not configured'}`
        : `gemini · ${model}${status ? (status.geminiConfigured ? '' : ' · no key') : ''}`;

  return (
    <div className="flex flex-col gap-3 lg:h-[calc(100vh-44px-36px)] lg:min-h-[560px]">
      {/* Header */}
      <div className="flex shrink-0 flex-col gap-2 border-b border-[#d4d4d4] pb-2.5 sm:flex-row sm:items-center sm:justify-between dark:border-[#2e3238]">
        <div>
          <h1 className="text-base font-semibold text-[#111111] dark:text-[#f0f0f0]">
            AI Agent
          </h1>
          <p className="mt-0.5 font-mono text-xs text-[#666666] dark:text-[#9ca3af]">
            {statusTag}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="AI provider"
            value={provider}
            onChange={(e) => setProvider(e.target.value as AgentProviderId)}
            className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-white px-2 text-xs text-[#111111] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
          >
            <option value="gemini">Gemini (default)</option>
            <option value="custom">Custom Endpoint</option>
            <option value="local">Local Offline</option>
          </select>

          {provider === 'gemini' && (
            <>
              <select
                aria-label="Gemini model"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-white px-2 text-xs text-[#111111] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
              >
                {GEMINI_AGENT_MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
              <select
                aria-label="Thinking level"
                value={thinkingLevel}
                onChange={(e) => setThinking(e.target.value as AgentThinkingLevel)}
                className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-white px-2 font-mono text-[11px] text-[#111111] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
              >
                <option value="minimal" disabled={model === 'gemini-4-hydrogen'}>
                  think:minimal
                </option>
                <option value="low">think:low</option>
                <option value="medium">think:medium</option>
                <option value="high">think:high</option>
              </select>
            </>
          )}
          <button
            type="button"
            onClick={handleClearChat}
            disabled={messages.length <= 1}
            className="min-h-[32px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-2.5 text-xs text-[#444444] hover:bg-[#e6e6e6] disabled:opacity-45 dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#d0d5dc] cursor-pointer"
          >
            Clear
          </button>
        </div>
      </div>

      {/* Main split */}
      <div className="grid flex-1 grid-cols-1 gap-3 lg:min-h-0 lg:grid-cols-[minmax(0,1fr)_300px]">
        {/* Chat pane */}
        <section className="flex min-h-[420px] flex-col border border-[#cfcfcf] bg-white lg:min-h-0 dark:border-[#2e3238] dark:bg-[#202327]">
          <div className="flex-1 space-y-3 overflow-y-auto p-3.5 vektor-scroll">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`border p-2.5 text-xs ${
                  msg.role === 'user'
                    ? 'ml-auto max-w-[85%] border-[#c4c4c4] bg-[#f4f4f4] dark:border-[#3d424a] dark:bg-[#2b2f36]'
                    : msg.error
                      ? 'max-w-[92%] border-[#e0b4b4] bg-[#fff5f5] text-[#c92a2a] dark:border-[#5c2b2e] dark:bg-[#2a1719] dark:text-[#ff8787]'
                      : 'max-w-[92%] border-[#e5e5e5] bg-white dark:border-[#2e3238] dark:bg-[#1a1c1f]'
                }`}
              >
                <div className="mb-1 flex items-center justify-between gap-2 font-mono text-[10px] text-[#666666] dark:text-[#9ca3af]">
                  <span>{msg.role === 'user' ? 'you' : msg.model || 'agent'}</span>
                  <span>
                    {new Date(msg.timestamp).toLocaleTimeString([], {
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                  </span>
                </div>
                <p className="whitespace-pre-wrap leading-relaxed text-[#1a1a1a] dark:text-[#e6e6e6]">
                  {msg.text}
                </p>

                {msg.actions && msg.actions.length > 0 && (
                  <div className="mt-2.5 space-y-1.5 border-t border-[#e5e5e5] pt-2 dark:border-[#2e3238]">
                    {msg.actions.map((action, idx) => {
                      const state = msg.actionStatuses?.[idx] ?? 'applied';
                      const readableLabel = msg.actionLabels?.[idx];
                      if (action.type === 'remove_identity') {
                        return (
                          <div
                            key={`${msg.id}_act_${idx}`}
                            className="flex flex-wrap items-center justify-between gap-2 border border-[#e0b4b4] bg-[#fff5f5] px-2.5 py-1.5 font-mono text-[11px] dark:border-[#5c2b2e] dark:bg-[#2a1719]"
                          >
                            <span className="text-[#c92a2a] dark:text-[#ff8787]">
                              {readableLabel ?? `remove: ${action.target}`} [{state.replace('_', ' ')}]
                            </span>
                            {state === 'pending_confirm' && (
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  onClick={() => handleConfirmRemove(msg.id, idx, action.target)}
                                  className="rounded-[2px] bg-[#c92a2a] px-2 py-0.5 text-[10px] font-medium text-white cursor-pointer"
                                >
                                  Confirm
                                </button>
                                <button
                                  type="button"
                                  onClick={() => handleCancelRemove(msg.id, idx)}
                                  className="rounded-[2px] border border-[#c4c4c4] bg-white px-2 py-0.5 text-[10px] text-[#333333] dark:border-[#3d424a] dark:bg-[#202327] dark:text-[#e6e6e6] cursor-pointer"
                                >
                                  Cancel
                                </button>
                              </div>
                            )}
                          </div>
                        );
                      }

                      const label =
                        readableLabel ??
                        (action.type === 'add_identity'
                          ? `added: ${action.name}${action.role ? ` (${action.role})` : ''}`
                          : `edited: ${action.target}${action.newName ? ` -> ${action.newName}` : ''}${action.newRole ? ` [${action.newRole}]` : ''}`);

                      return (
                        <div
                          key={`${msg.id}_act_${idx}`}
                          className="border border-[#d0e6f5] bg-[#f4faff] px-2.5 py-1 font-mono text-[11px] text-[#0c5c85] dark:border-[#1f4257] dark:bg-[#142530] dark:text-[#74c0fc]"
                        >
                          {label} [{state}]
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            ))}

            {sending && (
              <div className="max-w-[60%] border border-[#e5e5e5] bg-white p-2.5 font-mono text-xs text-[#666666] dark:border-[#2e3238] dark:bg-[#1a1c1f] dark:text-[#9ca3af]">
                thinking…
              </div>
            )}
            <div ref={endRef} />
          </div>

          <div className="border-t border-[#e5e5e5] p-2.5 dark:border-[#2e3238]">
            <div className="mb-2 flex flex-wrap gap-1.5">
              {['list identities', 'add Sara as engineer', 'summarize recent checks'].map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => void sendPrompt(q)}
                  disabled={sending}
                  className="rounded-[2px] border border-[#d4d4d4] bg-[#f6f6f6] px-2 py-1 font-mono text-[10px] text-[#444444] hover:bg-[#e9e9e9] disabled:opacity-50 dark:border-[#34383f] dark:bg-[#141618] dark:text-[#b5bcc5] dark:hover:bg-[#24272c] cursor-pointer"
                >
                  {q}
                </button>
              ))}
            </div>

            <form onSubmit={handleSubmit} className="flex gap-2">
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask the agent (e.g. add Ali as admin, rename Bob to Robert)…"
                aria-label="Message AI agent"
                className="min-h-[36px] flex-1 rounded-[2px] border border-[#c4c4c4] bg-white px-3 text-xs text-[#111111] placeholder:text-[#777777] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
              />
              <button
                type="submit"
                disabled={sending || !input.trim()}
                className="min-h-[36px] rounded-[2px] bg-[#1793d1] px-4 text-xs font-medium text-white hover:bg-[#137cb1] disabled:opacity-50 cursor-pointer"
              >
                Send
              </button>
            </form>
          </div>
        </section>

        {/* Right rail: Vault live snapshot + provider info */}
        <aside className="flex flex-col gap-3 lg:min-h-0">
          <section className="flex flex-1 flex-col overflow-hidden border border-[#cfcfcf] bg-white p-3 lg:min-h-0 dark:border-[#2e3238] dark:bg-[#202327]">
            <div className="flex shrink-0 items-center justify-between border-b border-[#e5e5e5] pb-2 dark:border-[#2e3238]">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-[#333333] dark:text-[#d0d5dc]">
                Vault ({profiles.length})
              </h2>
              <button
                type="button"
                onClick={onNavigateProfiles}
                className="text-xs text-[#1793d1] hover:underline cursor-pointer"
              >
                Manage
              </button>
            </div>
            <div className="mt-2 flex-1 overflow-y-auto vektor-scroll">
              {profiles.length === 0 ? (
                <p className="py-4 font-mono text-[11px] text-[#666666] dark:text-[#9ca3af]">
                  no identities yet
                </p>
              ) : (
                <ul className="divide-y divide-[#efefef] dark:divide-[#2e3238]">
                  {profiles.map((p) => (
                    <li key={p.id} className="flex items-center justify-between gap-2 py-1.5 text-xs">
                      <span className="truncate font-medium text-[#1a1a1a] dark:text-[#e6e6e6]">
                        {p.name}
                      </span>
                      <span className="shrink-0 font-mono text-[10px] text-[#666666] dark:text-[#9ca3af]">
                        {p.role || 'member'}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>

          <section className="shrink-0 border border-[#cfcfcf] bg-white p-3 dark:border-[#2e3238] dark:bg-[#202327]">
            <h2 className="border-b border-[#e5e5e5] pb-2 text-xs font-semibold uppercase tracking-wider text-[#333333] dark:border-[#2e3238] dark:text-[#d0d5dc]">
              Provider Setup
            </h2>
            <div className="mt-2 space-y-1.5 font-mono text-[11px] leading-relaxed text-[#555555] dark:text-[#9ca3af]">
              <p>
                Default: <span className="text-[#111111] dark:text-[#e6e6e6]">Gemini Helium</span> via server secret <span className="text-[#111111] dark:text-[#e6e6e6]">GEMINI_API_KEY</span>.
              </p>
              <p>
                Custom provider (OpenAI-compatible / Ollama): set <span className="text-[#111111] dark:text-[#e6e6e6]">CUSTOM_AI_BASE_URL</span>, <span className="text-[#111111] dark:text-[#e6e6e6]">CUSTOM_AI_API_KEY</span>, and <span className="text-[#111111] dark:text-[#e6e6e6]">CUSTOM_AI_MODEL</span> in <span className="text-[#111111] dark:text-[#e6e6e6]">Settings &gt; Secrets</span>.
              </p>
              <p>
                Only identity names/roles are sent to cloud agents — raw face &amp; voice vectors stay local.
              </p>
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
