import React, { useState } from 'react';
import {
  Terminal,
  Filter,
  RefreshCw,
  Eye,
  ChevronLeft,
  ChevronRight,
  RotateCcw,
} from 'lucide-react';
import { useLLMCalls } from '../api/hooks';
import type { LLMCallLog } from '../api/client';
import { formatUtcDateTime, formatLatency } from '../lib/format';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorState } from '../components/common/ErrorState';
import { EmptyState } from '../components/common/EmptyState';
import {
  LLMCallDetailModal,
  LLMStatusBadge,
} from '../components/inspector/LLMCallDetailModal';

const CANONICAL_PROMPTS = [
  'extract_claims',
  'classify_relation',
  'parse_query',
  'compose_answer',
  'tiebreak_entity',
];

const STATUS_OPTIONS = [
  { value: '', label: 'All Statuses' },
  { value: 'success', label: 'Success' },
  { value: 'cache_hit', label: 'Cache Hit' },
  { value: 'retry', label: 'Retry' },
  { value: 'error', label: 'Error' },
];

const LIMIT_OPTIONS = [10, 25, 50, 100];

export function InspectorPage(): React.JSX.Element {
  const [promptFilter, setPromptFilter] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('');
  const [limit, setLimit] = useState<number>(25);
  const [offset, setOffset] = useState<number>(0);
  const [selectedCall, setSelectedCall] = useState<LLMCallLog | null>(null);

  const queryParams = {
    prompt_id: promptFilter || undefined,
    status: statusFilter || undefined,
    limit,
    offset,
  };

  const {
    data: calls = [],
    isLoading,
    isError,
    error,
    refetch,
    isFetching,
  } = useLLMCalls(queryParams);

  const isFiltered = Boolean(promptFilter || statusFilter || offset > 0);

  const handleResetFilters = () => {
    setPromptFilter('');
    setStatusFilter('');
    setOffset(0);
  };

  const handlePromptChange = (val: string) => {
    setPromptFilter(val);
    setOffset(0);
  };

  const handleStatusChange = (val: string) => {
    setStatusFilter(val);
    setOffset(0);
  };

  const handleLimitChange = (val: number) => {
    setLimit(val);
    setOffset(0);
  };

  const handlePrevPage = () => {
    setOffset((prev) => Math.max(0, prev - limit));
  };

  const handleNextPage = () => {
    setOffset((prev) => prev + limit);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div
        className={
          'flex flex-col sm:flex-row sm:items-center sm:justify-between ' +
          'gap-4 pb-4 border-b border-slate-800'
        }
      >
        <div>
          <h2 className="text-lg font-bold text-white tracking-tight flex items-center gap-2">
            <Terminal className="w-5 h-5 text-indigo-400" />
            <span>LLM Inspector</span>
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Audit recorded provider calls, prompts, completions, latencies, cache hits, and errors.
          </p>
        </div>
        <button
          type="button"
          onClick={() => refetch()}
          disabled={isFetching}
          className={
            'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 ' +
            'hover:bg-slate-700 text-slate-200 text-xs font-medium border ' +
            'border-slate-700 transition disabled:opacity-50 self-start sm:self-auto'
          }
          title="Refresh LLM call records"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${isFetching ? 'animate-spin' : ''}`} />
          <span>Refresh</span>
        </button>
      </div>

      {/* Filter Toolbar */}
      <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-3">
        <div className="flex items-center justify-between text-xs font-medium text-slate-300">
          <span className="flex items-center gap-1.5">
            <Filter className="w-3.5 h-3.5 text-indigo-400" />
            <span>Filters</span>
          </span>
          {isFiltered && (
            <button
              type="button"
              onClick={handleResetFilters}
              className={
                'inline-flex items-center gap-1 text-[11px] text-indigo-400 ' +
                'hover:text-indigo-300 transition'
              }
            >
              <RotateCcw className="w-3 h-3" />
              <span>Reset filters</span>
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 lg:grid-cols-4 gap-3 text-xs">
          {/* Prompt ID Filter */}
          <div>
            <label
              htmlFor="prompt-select"
              className="block text-[11px] font-medium text-slate-400 mb-1"
            >
              Prompt ID
            </label>
            <select
              id="prompt-select"
              value={promptFilter}
              onChange={(e) => handlePromptChange(e.target.value)}
              className={
                'w-full px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-800 ' +
                'text-slate-200 text-xs focus:outline-none focus:border-indigo-500'
              }
            >
              <option value="">All Prompts</option>
              {CANONICAL_PROMPTS.map((prompt) => (
                <option key={prompt} value={prompt}>
                  {prompt}
                </option>
              ))}
            </select>
          </div>

          {/* Status Filter */}
          <div>
            <label
              htmlFor="status-select"
              className="block text-[11px] font-medium text-slate-400 mb-1"
            >
              Status
            </label>
            <select
              id="status-select"
              value={statusFilter}
              onChange={(e) => handleStatusChange(e.target.value)}
              className={
                'w-full px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-800 ' +
                'text-slate-200 text-xs focus:outline-none focus:border-indigo-500'
              }
            >
              {STATUS_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          {/* Limit Selector */}
          <div>
            <label
              htmlFor="limit-select"
              className="block text-[11px] font-medium text-slate-400 mb-1"
            >
              Page Size
            </label>
            <select
              id="limit-select"
              value={limit}
              onChange={(e) => handleLimitChange(Number(e.target.value))}
              className={
                'w-full px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-800 ' +
                'text-slate-200 text-xs focus:outline-none focus:border-indigo-500'
              }
            >
              {LIMIT_OPTIONS.map((size) => (
                <option key={size} value={size}>
                  {size} records
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Loading State */}
      {isLoading && (
        <div className="py-12">
          <LoadingSpinner label="Loading LLM calls..." />
        </div>
      )}

      {/* Error State */}
      {isError && (
        <ErrorState
          error={error}
          title="Failed to load LLM call audit records"
          onRetry={() => refetch()}
        />
      )}

      {/* Empty State */}
      {!isLoading && !isError && calls.length === 0 && (
        <EmptyState
          icon={Terminal}
          title={isFiltered ? 'No LLM Calls Found' : 'No Recorded LLM Calls'}
          description={
            isFiltered
              ? 'No LLM calls matched the selected filter criteria. Try resetting your filters.'
              : 'The LLM provider call log is currently empty. Run an ingestion or scenario replay.'
          }
          action={
            isFiltered
              ? {
                  label: 'Reset Filters',
                  onClick: handleResetFilters,
                }
              : undefined
          }
        />
      )}

      {/* Data Table */}
      {!isLoading && !isError && calls.length > 0 && (
        <div className="space-y-3">
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/40">
            <table className="w-full text-left text-xs text-slate-300">
              <thead
                className={
                  'bg-slate-950/60 text-[11px] uppercase tracking-wider ' +
                  'text-slate-400 border-b border-slate-800'
                }
              >
                <tr>
                  <th className="py-3 px-4 font-semibold">Timestamp</th>
                  <th className="py-3 px-4 font-semibold">Prompt ID</th>
                  <th className="py-3 px-4 font-semibold">Provider / Model</th>
                  <th className="py-3 px-4 font-semibold">Latency</th>
                  <th className="py-3 px-4 font-semibold">Status</th>
                  <th className="py-3 px-4 font-semibold hidden md:table-cell">Summary</th>
                  <th className="py-3 px-4 font-semibold text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-normal">
                {calls.map((call) => (
                  <tr
                    key={call.id}
                    onClick={() => setSelectedCall(call)}
                    className="hover:bg-slate-800/40 transition cursor-pointer group"
                  >
                    <td
                      className="py-3 px-4 whitespace-nowrap text-slate-400 font-mono text-[11px]"
                    >
                      {formatUtcDateTime(call.timestamp)}
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap">
                      <span
                        className={
                          'font-mono text-indigo-300 font-medium bg-indigo-950/40 ' +
                          'px-2 py-0.5 rounded border border-indigo-900/50'
                        }
                      >
                        {call.prompt_id}
                      </span>
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap">
                      <span className="capitalize text-slate-200 font-medium">
                        {call.provider}
                      </span>
                      <span className="text-slate-500 mx-1.5">/</span>
                      <span className="text-slate-400 font-mono text-[11px]">
                        {call.model}
                      </span>
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap font-mono text-slate-300">
                      {formatLatency(call.latency_ms)}
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap">
                      <LLMStatusBadge status={call.status} />
                    </td>
                    <td className="py-3 px-4 hidden md:table-cell max-w-xs truncate text-slate-400">
                      {call.prompt_summary || '—'}
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap text-right">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedCall(call);
                        }}
                        className={
                          'inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 ' +
                          'group-hover:bg-indigo-600 text-slate-300 group-hover:text-white ' +
                          'text-[11px] font-medium transition'
                        }
                      >
                        <Eye className="w-3 h-3" />
                        <span>Inspect</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Pagination Controls */}
          <div className="flex items-center justify-between px-2 text-xs text-slate-400">
            <div>
              <span>
                Showing {offset + 1}–{offset + calls.length} records
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handlePrevPage}
                disabled={offset === 0}
                className={
                  'inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 ' +
                  'hover:bg-slate-700 text-slate-200 text-xs border border-slate-700 ' +
                  'transition disabled:opacity-40 disabled:cursor-not-allowed'
                }
              >
                <ChevronLeft className="w-3.5 h-3.5" />
                <span>Previous</span>
              </button>
              <button
                type="button"
                onClick={handleNextPage}
                disabled={calls.length < limit}
                className={
                  'inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 ' +
                  'hover:bg-slate-700 text-slate-200 text-xs border border-slate-700 ' +
                  'transition disabled:opacity-40 disabled:cursor-not-allowed'
                }
              >
                <span>Next</span>
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Detail Inspection Modal */}
      <LLMCallDetailModal
        call={selectedCall}
        onClose={() => setSelectedCall(null)}
      />
    </div>
  );
}
