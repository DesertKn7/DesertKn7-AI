import { useMemo, useState } from 'react';
import {
  decisionLabel,
  formatLatency,
  formatScorePercent,
  historyToCsv,
} from '../engine/biometricEngine';
import type { DecisionStatus, Modality, RecognitionResult } from '../types/biometric';
import { ConfirmDialog } from './ConfirmDialog';

interface HistoryViewProps {
  history: RecognitionResult[];
  onClearHistory: () => void;
}

export function HistoryView({ history, onClearHistory }: HistoryViewProps) {
  const [modalityFilter, setModalityFilter] = useState<'all' | Modality>('all');
  const [statusFilter, setStatusFilter] = useState<'all' | DecisionStatus>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [confirmClear, setConfirmClear] = useState(false);

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return history.filter((item) => {
      if (modalityFilter !== 'all' && item.modality !== modalityFilter) return false;
      if (statusFilter !== 'all' && item.status !== statusFilter) return false;
      if (q) {
        const name = (item.matchedName ?? 'unknown').toLowerCase();
        const src = (item.sourceLabel ?? '').toLowerCase();
        if (!name.includes(q) && !src.includes(q)) return false;
      }
      return true;
    });
  }, [history, modalityFilter, statusFilter, searchQuery]);

  const handleExportCsv = () => {
    const csv = historyToCsv(filtered);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `desertkn7-log-${new Date().toISOString().slice(0, 10)}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const formatTime = (ts: number) =>
    new Date(ts).toLocaleString([], {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });

  const statusClass = (status: DecisionStatus) => {
    if (status === 'verified') return 'text-[#2b8a3e] dark:text-[#69db7c]';
    if (status === 'uncertain') return 'text-[#d9480f] dark:text-[#ffa94d]';
    if (status === 'unknown') return 'text-[#c92a2a] dark:text-[#ff8787]';
    return 'text-[#555555] dark:text-[#9ca3af]';
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 border-b border-[#d4d4d4] pb-3 sm:flex-row sm:items-center sm:justify-between dark:border-[#2e3238]">
        <div>
          <h1 className="text-base font-semibold text-[#111111] dark:text-[#f0f0f0]">
            History
          </h1>
          <p className="mt-0.5 font-mono text-xs text-[#666666] dark:text-[#9ca3af]">
            {filtered.length} local entr{filtered.length === 1 ? 'y' : 'ies'}
          </p>
        </div>

        <div className="flex items-center gap-2 self-start sm:self-auto">
          <button
            type="button"
            disabled={filtered.length === 0}
            onClick={handleExportCsv}
            className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#1a1a1a] hover:bg-[#e6e6e6] disabled:opacity-45 dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] whitespace-nowrap cursor-pointer"
          >
            Export CSV
          </button>
          <button
            type="button"
            disabled={history.length === 0}
            onClick={() => setConfirmClear(true)}
            className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3 text-xs font-medium text-[#c92a2a] hover:bg-[#fff5f5] disabled:opacity-45 dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#ff8787] whitespace-nowrap cursor-pointer"
          >
            Clear
          </button>
        </div>
      </div>

      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <input
          type="search"
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          placeholder="Filter by identity or source"
          aria-label="Search history entries"
          className="block w-full min-h-[34px] sm:max-w-xs rounded-[2px] border border-[#c4c4c4] bg-white px-3 text-xs text-[#111111] placeholder:text-[#777777] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
        />

        <div className="grid grid-cols-2 gap-2 sm:flex sm:items-center sm:gap-3">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:gap-2">
            <label htmlFor="history-modality-filter" className="text-xs text-[#555555] dark:text-[#9ca3af]">
              Mode
            </label>
            <select
              id="history-modality-filter"
              value={modalityFilter}
              onChange={(e) => setModalityFilter(e.target.value as 'all' | Modality)}
              className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-white px-2.5 text-xs text-[#111111] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
            >
              <option value="all">All</option>
              <option value="dual">Dual</option>
              <option value="face">Face</option>
              <option value="voice">Voice</option>
            </select>
          </div>

          <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:gap-2">
            <label htmlFor="history-status-filter" className="text-xs text-[#555555] dark:text-[#9ca3af]">
              Outcome
            </label>
            <select
              id="history-status-filter"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as 'all' | DecisionStatus)}
              className="min-h-[34px] rounded-[2px] border border-[#c4c4c4] bg-white px-2.5 text-xs text-[#111111] focus:border-[#1793d1] focus:outline-none dark:border-[#34383f] dark:bg-[#141618] dark:text-[#f0f0f0]"
            >
              <option value="all">All</option>
              <option value="verified">Verified</option>
              <option value="uncertain">Needs Review</option>
              <option value="unknown">Unrecognized</option>
              <option value="no_profiles">No Profiles</option>
            </select>
          </div>
        </div>
      </div>

      <div className="border border-[#cfcfcf] bg-white dark:border-[#2e3238] dark:bg-[#202327]">
        {filtered.length === 0 ? (
          <div className="px-5 py-10 text-center font-mono text-xs text-[#555555] dark:text-[#9ca3af]">
            no log entries
          </div>
        ) : (
          <>
            <ul className="divide-y divide-[#e5e5e5] sm:hidden dark:divide-[#2e3238]">
              {filtered.map((entry) => (
                <li key={entry.id} className="p-3 space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-[#111111] dark:text-[#f0f0f0] truncate">
                      {entry.matchedName ?? 'Unknown'}
                    </span>
                    <span className={`font-mono text-[11px] font-medium whitespace-nowrap ${statusClass(entry.status)}`}>
                      {decisionLabel(entry.status)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between font-mono text-[11px] text-[#666666] dark:text-[#9ca3af]">
                    <span>{formatTime(entry.timestamp)} · {entry.modality}</span>
                    <span className="tabular-nums text-[#222222] dark:text-[#d0d5dc]">
                      {formatScorePercent(entry.score)} · {formatLatency(entry.totalLatencyMs)}
                    </span>
                  </div>
                </li>
              ))}
            </ul>

            <div className="hidden sm:block overflow-x-auto vektor-scroll">
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead className="border-b border-[#d4d4d4] bg-[#efefef] font-mono text-[11px] uppercase text-[#444444] dark:border-[#2e3238] dark:bg-[#16181c] dark:text-[#9ca3af]">
                  <tr>
                    <th className="px-3.5 py-2.5 font-medium">Time</th>
                    <th className="px-3.5 py-2.5 font-medium">Identity</th>
                    <th className="px-3.5 py-2.5 font-medium">Outcome</th>
                    <th className="px-3.5 py-2.5 font-medium">Mode</th>
                    <th className="px-3.5 py-2.5 text-right font-medium">Score</th>
                    <th className="px-3.5 py-2.5 text-right font-medium">Latency</th>
                    <th className="px-3.5 py-2.5 font-medium">Source</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#ececec] dark:divide-[#2e3238]">
                  {filtered.map((entry) => (
                    <tr key={entry.id} className="hover:bg-[#f7f7f7] dark:hover:bg-[#262a30]">
                      <td className="px-3.5 py-2.5 font-mono tabular-nums text-[#555555] dark:text-[#9ca3af] whitespace-nowrap">
                        {formatTime(entry.timestamp)}
                      </td>
                      <td className="px-3.5 py-2.5 font-medium text-[#111111] dark:text-[#f0f0f0] whitespace-nowrap">
                        {entry.matchedName ?? 'Unknown'}
                      </td>
                      <td className={`px-3.5 py-2.5 font-mono font-medium whitespace-nowrap ${statusClass(entry.status)}`}>
                        {decisionLabel(entry.status)}
                      </td>
                      <td className="px-3.5 py-2.5 font-mono text-[#555555] dark:text-[#b5bcc5] whitespace-nowrap">
                        {entry.modality}
                      </td>
                      <td className="px-3.5 py-2.5 text-right font-mono tabular-nums text-[#111111] dark:text-[#f0f0f0] whitespace-nowrap">
                        {formatScorePercent(entry.score)}
                      </td>
                      <td className="px-3.5 py-2.5 text-right font-mono tabular-nums text-[#555555] dark:text-[#b5bcc5] whitespace-nowrap">
                        {formatLatency(entry.totalLatencyMs)}
                      </td>
                      <td className="px-3.5 py-2.5 font-mono text-[#666666] dark:text-[#9ca3af] truncate max-w-[200px]">
                        {entry.sourceLabel}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>

      <ConfirmDialog
        open={confirmClear}
        title="Clear local log?"
        description="Delete all recorded recognition events on this device. Profiles remain intact."
        confirmLabel="Clear"
        onCancel={() => setConfirmClear(false)}
        onConfirm={() => {
          onClearHistory();
          setConfirmClear(false);
        }}
      />
    </div>
  );
}
