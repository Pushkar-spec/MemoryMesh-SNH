import React, { useState } from 'react';
import {
  X,
  Copy,
  Check,
  Terminal,
  Clock,
  Cpu,
  AlertTriangle,
  Zap,
  CheckCircle2,
  XCircle,
  RefreshCw,
} from 'lucide-react';
import type { LLMCallLog } from '../../api/client';
import { formatUtcDateTime, formatLatency } from '../../lib/format';

interface LLMCallDetailModalProps {
  call: LLMCallLog | null;
  onClose: () => void;
}

export function LLMStatusBadge({
  status,
  className = '',
}: {
  status: string;
  className?: string;
}): React.JSX.Element {
  const norm = status.toLowerCase();
  const base =
    'inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold';

  switch (norm) {
    case 'success':
      return (
        <span
          className={
            `${base} bg-emerald-950/60 text-emerald-300 ` +
            `border border-emerald-800/80 ${className}`
          }
        >
          <CheckCircle2 className="w-3.5 h-3.5" />
          <span>Success</span>
        </span>
      );
    case 'cache_hit':
      return (
        <span
          className={
            `${base} bg-cyan-950/60 text-cyan-300 ` +
            `border border-cyan-800/80 ${className}`
          }
        >
          <Zap className="w-3.5 h-3.5" />
          <span>Cache Hit</span>
        </span>
      );
    case 'retry':
      return (
        <span
          className={
            `${base} bg-amber-950/60 text-amber-300 ` +
            `border border-amber-800/80 ${className}`
          }
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Retry</span>
        </span>
      );
    case 'error':
      return (
        <span
          className={
            `${base} bg-rose-950/70 text-rose-300 ` +
            `border border-rose-800/80 ${className}`
          }
        >
          <XCircle className="w-3.5 h-3.5" />
          <span>Error</span>
        </span>
      );
    default:
      return (
        <span
          className={
            `${base} bg-slate-800 text-slate-300 ` +
            `border border-slate-700 ${className}`
          }
        >
          <span>{status}</span>
        </span>
      );
  }
}

export function LLMCallDetailModal({
  call,
  onClose,
}: LLMCallDetailModalProps): React.JSX.Element | null {
  const [copiedSection, setCopiedSection] = useState<string | null>(null);

  if (!call) return null;

  const handleCopy = (text: string, section: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedSection(section);
    setTimeout(() => setCopiedSection(null), 2000);
  };

  const parsedJsonFormatted = call.parsed_json
    ? JSON.stringify(call.parsed_json, null, 2)
    : null;

  const copyBtn =
    'inline-flex items-center gap-1 text-[11px] text-slate-400 ' +
    'hover:text-indigo-400 transition';

  const codeBox =
    'p-3 rounded-lg bg-slate-950/80 border border-slate-800 font-mono text-xs';

  return (
    <div
      className={
        'fixed inset-0 z-50 flex items-center justify-center p-4 ' +
        'bg-slate-950/80 backdrop-blur-sm overflow-y-auto'
      }
      onClick={onClose}
    >
      <div
        className={
          'relative w-full max-w-3xl my-8 bg-slate-900 border border-slate-800 ' +
          'rounded-xl shadow-2xl flex flex-col max-h-[90vh] overflow-hidden'
        }
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div
          className={
            'flex items-center justify-between px-6 py-4 border-b border-slate-800 ' +
            'bg-slate-950/40 shrink-0'
          }
        >
          <div className="flex items-center gap-3">
            <div
              className={
                'p-2 rounded-lg bg-indigo-950/60 text-indigo-400 ' +
                'border border-indigo-800/50'
              }
            >
              <Terminal className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-bold text-white font-mono">{call.id}</h3>
                <LLMStatusBadge status={call.status} />
              </div>
              <p className="text-xs text-slate-400 mt-0.5">
                Prompt task:{' '}
                <span className="text-slate-200 font-mono font-medium">
                  {call.prompt_id}
                </span>
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className={
              'p-1.5 rounded-lg text-slate-400 hover:text-white ' +
              'hover:bg-slate-800 transition'
            }
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-6 space-y-5 overflow-y-auto flex-1 text-xs">
          {/* Metadata Grid */}
          <div
            className={
              'grid grid-cols-2 sm:grid-cols-4 gap-3 p-3.5 rounded-lg ' +
              'bg-slate-950/60 border border-slate-800/80'
            }
          >
            <div>
              <span
                className="text-[11px] font-medium text-slate-400 mb-0.5 flex items-center gap-1"
              >
                <Clock className="w-3 h-3 text-slate-400" /> Timestamp
              </span>
              <span className="text-slate-200 font-mono text-[11px]">
                {formatUtcDateTime(call.timestamp)}
              </span>
            </div>
            <div>
              <span
                className="text-[11px] font-medium text-slate-400 mb-0.5 flex items-center gap-1"
              >
                <Cpu className="w-3 h-3 text-slate-400" /> Provider
              </span>
              <span className="text-slate-200 font-mono text-[11px] capitalize">
                {call.provider}
              </span>
            </div>
            <div>
              <span className="block text-[11px] font-medium text-slate-400 mb-0.5">
                Model
              </span>
              <span
                className="text-slate-200 font-mono text-[11px] truncate block"
                title={call.model}
              >
                {call.model}
              </span>
            </div>
            <div>
              <span className="block text-[11px] font-medium text-slate-400 mb-0.5">
                Latency
              </span>
              <span className="text-slate-200 font-mono text-[11px]">
                {formatLatency(call.latency_ms)}
              </span>
            </div>
          </div>

          {/* Error Banner if Present */}
          {call.error && (
            <div
              className={
                'p-3.5 rounded-lg bg-rose-950/40 border border-rose-800/80 ' +
                'text-rose-200 space-y-1'
              }
            >
              <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-300">
                <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
                <span>Error Information</span>
              </div>
              <pre
                className="text-[11px] font-mono text-rose-300/90 whitespace-pre-wrap break-all"
              >
                {call.error}
              </pre>
            </div>
          )}

          {/* Prompt Summary */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
                Prompt Summary
              </h4>
              <button
                type="button"
                onClick={() => handleCopy(call.prompt_summary, 'summary')}
                className={copyBtn}
              >
                {copiedSection === 'summary' ? (
                  <>
                    <Check className="w-3 h-3 text-emerald-400" />
                    <span className="text-emerald-400">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>
            <div className={`${codeBox} text-slate-300 whitespace-pre-wrap break-words`}>
              {call.prompt_summary || '—'}
            </div>
          </div>

          {/* Parsed JSON Structured Output */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
                Parsed Structured Output
              </h4>
              {parsedJsonFormatted && (
                <button
                  type="button"
                  onClick={() => handleCopy(parsedJsonFormatted, 'json')}
                  className={copyBtn}
                >
                  {copiedSection === 'json' ? (
                    <>
                      <Check className="w-3 h-3 text-emerald-400" />
                      <span className="text-emerald-400">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              )}
            </div>
            <div className={`${codeBox} max-h-56 overflow-y-auto`}>
              {parsedJsonFormatted ? (
                <pre className="text-emerald-400 whitespace-pre-wrap break-all">
                  {parsedJsonFormatted}
                </pre>
              ) : (
                <span className="text-slate-500 italic">
                  No structured JSON payload recorded
                </span>
              )}
            </div>
          </div>

          {/* Raw Provider Response */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
                Raw Completion Response
              </h4>
              {call.response_raw && (
                <button
                  type="button"
                  onClick={() => handleCopy(call.response_raw, 'raw')}
                  className={copyBtn}
                >
                  {copiedSection === 'raw' ? (
                    <>
                      <Check className="w-3 h-3 text-emerald-400" />
                      <span className="text-emerald-400">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              )}
            </div>
            <div className={`${codeBox} max-h-48 overflow-y-auto text-slate-300`}>
              <pre className="whitespace-pre-wrap break-all">
                {call.response_raw || '—'}
              </pre>
            </div>
          </div>
        </div>

        {/* Modal Footer */}
        <div
          className={
            'flex items-center justify-end px-6 py-3 border-t border-slate-800 ' +
            'bg-slate-950/40 shrink-0'
          }
        >
          <button
            type="button"
            onClick={onClose}
            className={
              'px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 ' +
              'text-slate-200 text-xs font-medium border border-slate-700 transition'
            }
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
