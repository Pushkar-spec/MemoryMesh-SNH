import React from 'react';
import {
  BarChart3,
  RefreshCw,
  Clock,
  Layers,
  HelpCircle,
  Hash,
  AlertTriangle,
  FileText,
} from 'lucide-react';
import { useEvalSummary, useEvalReport } from '../api/hooks';
import { formatUtcDateTime } from '../lib/format';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorState } from '../components/common/ErrorState';
import { EmptyState } from '../components/common/EmptyState';
import { SafeMarkdownViewer } from '../components/evaluation/SafeMarkdownViewer';

interface MetricRowDef {
  key: string;
  label: string;
  desc: string;
  format: 'percentage' | 'decimal' | 'latency' | 'integer' | 'auto';
}

const CANONICAL_METRICS: MetricRowDef[] = [
  {
    key: 'current_accuracy',
    label: 'Current Accuracy',
    desc: '% of current queries matching ground truth value',
    format: 'percentage',
  },
  {
    key: 'as_of_accuracy',
    label: 'As-Of Accuracy',
    desc: '% of point-in-time historical queries matching ground truth',
    format: 'percentage',
  },
  {
    key: 'history_accuracy',
    label: 'History Accuracy',
    desc: '% of queries where chronological value sequence is correct',
    format: 'percentage',
  },
  {
    key: 'stale_answer_rate',
    label: 'Stale Answer Rate',
    desc: '% of answers returning superseded or forbidden values',
    format: 'percentage',
  },
  {
    key: 'conflict_recall',
    label: 'Conflict Recall',
    desc: '% of genuine conflicts flagged by engine',
    format: 'percentage',
  },
  {
    key: 'conflict_false_alarm_rate',
    label: 'Conflict False Alarm Rate',
    desc: '% of unconflicted queries mistakenly flagged',
    format: 'percentage',
  },
  {
    key: 'impact_recall',
    label: 'Impact Recall',
    desc: '% of affected downstream dependents correctly identified',
    format: 'percentage',
  },
  {
    key: 'impact_precision',
    label: 'Impact Precision',
    desc: '% of flagged dependent memories that are genuine dependents',
    format: 'percentage',
  },
  {
    key: 'provenance_correctness',
    label: 'Provenance Correctness',
    desc: '% of answers citing expected source and rule',
    format: 'percentage',
  },
  {
    key: 'abstention_accuracy',
    label: 'Abstention Accuracy',
    desc: '% of unrecorded/unsupported queries safely abstained',
    format: 'percentage',
  },
  {
    key: 'engine_decision_accuracy',
    label: 'Engine Decision Accuracy',
    desc: '% of ingestion claims matching expected rule ID',
    format: 'percentage',
  },
  {
    key: 'avg_llm_calls_per_question',
    label: 'Avg LLM Calls / Query',
    desc: 'Mean LLM invocations required per question',
    format: 'decimal',
  },
  {
    key: 'avg_latency_per_question',
    label: 'Avg Latency / Query',
    desc: 'Mean answer latency per question',
    format: 'latency',
  },
];

function getSystemBadge(sysId: string): React.JSX.Element {
  const norm = sysId.toLowerCase();
  if (
    norm.includes('b0') ||
    norm.includes('baseline') ||
    norm.includes('naive')
  ) {
    return (
      <span
        className={
          'px-2 py-0.5 rounded text-[10px] font-semibold bg-slate-800 ' +
          'text-slate-300 border border-slate-700'
        }
      >
        Baseline
      </span>
    );
  }
  if (norm.includes('structured')) {
    return (
      <span
        className={
          'px-2 py-0.5 rounded text-[10px] font-semibold bg-indigo-950/60 ' +
          'text-indigo-300 border border-indigo-800/80'
        }
      >
        Canonical G2
      </span>
    );
  }
  if (norm.includes('engine-only') || norm.includes('engine')) {
    return (
      <span
        className={
          'px-2 py-0.5 rounded text-[10px] font-semibold bg-cyan-950/60 ' +
          'text-cyan-300 border border-cyan-800/80'
        }
      >
        Deterministic
      </span>
    );
  }
  if (norm.includes('e2e') || norm.includes('end-to-end')) {
    return (
      <span
        className={
          'px-2 py-0.5 rounded text-[10px] font-semibold bg-emerald-950/60 ' +
          'text-emerald-300 border border-emerald-800/80'
        }
      >
        Full System
      </span>
    );
  }
  return (
    <span
      className={
        'px-2 py-0.5 rounded text-[10px] font-semibold bg-slate-800 ' +
        'text-slate-400 border border-slate-700'
      }
    >
      Variant
    </span>
  );
}

function formatMetricCell(
  value: number | null | undefined,
  format: 'percentage' | 'decimal' | 'latency' | 'integer' | 'auto'
): React.JSX.Element {
  if (value === null || value === undefined || isNaN(value)) {
    return <span className="text-slate-500 font-mono italic">n/a</span>;
  }

  if (format === 'percentage') {
    return (
      <span className="font-mono text-slate-200">
        {(value * 100).toFixed(1)}%
      </span>
    );
  }

  if (format === 'decimal') {
    return (
      <span className="font-mono text-slate-200">
        {value.toFixed(2)}
      </span>
    );
  }

  if (format === 'latency') {
    const display =
      value < 1
        ? `${Math.round(value * 1000)}ms (${value.toFixed(2)}s)`
        : `${value.toFixed(2)}s`;
    return <span className="font-mono text-slate-200">{display}</span>;
  }

  if (format === 'integer') {
    return (
      <span className="font-mono text-slate-200">
        {Math.round(value).toString()}
      </span>
    );
  }

  if (value >= 0 && value <= 1 && !Number.isInteger(value)) {
    return (
      <span className="font-mono text-slate-200">
        {(value * 100).toFixed(1)}%
      </span>
    );
  }
  return (
    <span className="font-mono text-slate-200">
      {value.toString()}
    </span>
  );
}

export function EvaluationPage(): React.JSX.Element {
  const {
    data: summary,
    isLoading: summaryLoading,
    isError: summaryIsError,
    error: summaryError,
    refetch: refetchSummary,
    isFetching: isFetchingSummary,
  } = useEvalSummary();

  const {
    data: reportText,
    isLoading: reportLoading,
    isError: reportIsError,
    error: reportError,
    refetch: refetchReport,
    isFetching: isFetchingReport,
  } = useEvalReport();

  const isRefreshing = isFetchingSummary || isFetchingReport;

  const handleRefreshAll = () => {
    refetchSummary();
    refetchReport();
  };

  const systems = summary?.systems || [];

  // Compute all metrics to display: canonical first, then any extra backend keys
  const renderedMetrics = React.useMemo(() => {
    if (!summary?.metrics) return [];
    const keysInBackend = Object.keys(summary.metrics);
    const result: MetricRowDef[] = [];

    // Add canonical metrics present in backend
    for (const def of CANONICAL_METRICS) {
      if (keysInBackend.includes(def.key)) {
        result.push(def);
      }
    }

    // Add any remaining dynamic metrics
    const addedKeys = new Set(result.map((m) => m.key));
    for (const k of keysInBackend) {
      if (!addedKeys.has(k)) {
        const readableLabel = k
          .split('_')
          .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
          .join(' ');
        result.push({
          key: k,
          label: readableLabel,
          desc: '',
          format: 'auto',
        });
      }
    }

    return result;
  }, [summary?.metrics]);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div
        className={
          'flex flex-col sm:flex-row sm:items-center sm:justify-between ' +
          'gap-4 pb-4 border-b border-slate-800'
        }
      >
        <div>
          <h2 className="text-lg font-bold text-white tracking-tight flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-indigo-400" />
            <span>Evaluation Dashboard</span>
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Review automated benchmarks, G1/G2 quality gate results, ablation
            comparisons, and Section H verification.
          </p>
        </div>
        <button
          type="button"
          onClick={handleRefreshAll}
          disabled={isRefreshing}
          className={
            'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 ' +
            'hover:bg-slate-700 text-slate-200 text-xs font-medium border ' +
            'border-slate-700 transition disabled:opacity-50 self-start sm:self-auto'
          }
          title="Refresh evaluation benchmark results"
        >
          <RefreshCw
            className={`w-3.5 h-3.5 ${isRefreshing ? 'animate-spin' : ''}`}
          />
          <span>Refresh</span>
        </button>
      </div>

      {/* Main Content Area */}
      {summaryLoading ? (
        <div className="py-20">
          <LoadingSpinner />
        </div>
      ) : summaryIsError ? (
        <ErrorState
          title="Failed to load evaluation benchmark results"
          error={summaryError}
          onRetry={() => refetchSummary()}
        />
      ) : !summary ? (
        <EmptyState
          icon={BarChart3}
          title="No evaluation results found"
          description={
            "Run 'make eval' to generate evaluation benchmark results, " +
            'ablation comparisons, and summary metrics.'
          }
          action={{
            label: 'Refresh benchmarks',
            onClick: handleRefreshAll,
          }}
        />
      ) : systems.length === 0 ? (
        <EmptyState
          icon={BarChart3}
          title="No evaluation systems found"
          description="Evaluation results do not contain system comparison metadata."
          action={{
            label: 'Refresh benchmarks',
            onClick: handleRefreshAll,
          }}
        />
      ) : (
        <div className="space-y-6">
          {/* Overview Metadata Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1">
              <span className="flex items-center gap-1 text-[11px] font-medium text-slate-400">
                <Hash className="w-3.5 h-3.5 text-indigo-400" />
                <span>Run ID</span>
              </span>
              <p className="text-xs font-bold text-white font-mono truncate">
                {summary.run_id}
              </p>
            </div>

            <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1">
              <span className="flex items-center gap-1 text-[11px] font-medium text-slate-400">
                <Clock className="w-3.5 h-3.5 text-indigo-400" />
                <span>Created At</span>
              </span>
              <p className="text-xs font-bold text-slate-200">
                {formatUtcDateTime(summary.created_at)}
              </p>
            </div>

            <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1">
              <span className="flex items-center gap-1 text-[11px] font-medium text-slate-400">
                <Layers className="w-3.5 h-3.5 text-indigo-400" />
                <span>Mode</span>
              </span>
              <div>
                <span
                  className={
                    'inline-block px-2 py-0.5 rounded text-[10px] font-semibold ' +
                    'bg-indigo-950/60 text-indigo-300 border border-indigo-800/80 uppercase'
                  }
                >
                  {summary.mode}
                </span>
              </div>
            </div>

            <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1">
              <span className="flex items-center gap-1 text-[11px] font-medium text-slate-400">
                <BarChart3 className="w-3.5 h-3.5 text-emerald-400" />
                <span>Scenarios</span>
              </span>
              <p className="text-base font-bold text-white">
                {summary.scenarios}
              </p>
            </div>

            <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1">
              <span className="flex items-center gap-1 text-[11px] font-medium text-slate-400">
                <HelpCircle className="w-3.5 h-3.5 text-cyan-400" />
                <span>Questions</span>
              </span>
              <p className="text-base font-bold text-white">
                {summary.questions}
              </p>
            </div>
          </div>

          {/* Cross-System Metrics Comparison Table */}
          <div className="space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1">
              <div>
                <h3 className="text-sm font-bold text-white tracking-tight">
                  Cross-System Evaluation Benchmarks
                </h3>
                <p className="text-xs text-slate-400">
                  Head-to-head metrics comparing Naive RAG baseline (B0) against
                  MemoryMesh resolution variants.
                </p>
              </div>
              <span className="text-[11px] font-mono text-slate-500">
                {systems.length} systems evaluated
              </span>
            </div>

            <div
              className={
                'overflow-x-auto rounded-xl border border-slate-800 ' +
                'bg-slate-900/40 shadow-sm'
              }
            >
              <table className="w-full text-left text-xs text-slate-300">
                <thead
                  className={
                    'bg-slate-950/80 border-b border-slate-800 ' +
                    'text-slate-400 text-[11px] uppercase tracking-wider'
                  }
                >
                  <tr>
                    <th className="py-3 px-4 font-semibold w-72">Metric</th>
                    {systems.map((sysId) => (
                      <th
                        key={sysId}
                        className="py-3 px-4 font-semibold text-center whitespace-nowrap"
                      >
                        <div className="flex flex-col items-center gap-1">
                          <span className="text-white text-xs font-bold">
                            {sysId}
                          </span>
                          {getSystemBadge(sysId)}
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-normal">
                  {renderedMetrics.map((row) => (
                    <tr
                      key={row.key}
                      className="hover:bg-slate-800/30 transition group"
                    >
                      <td className="py-3 px-4">
                        <div className="space-y-0.5">
                          <span className="font-semibold text-slate-200">
                            {row.label}
                          </span>
                          {row.desc && (
                            <p className="text-[11px] text-slate-400 hidden sm:block">
                              {row.desc}
                            </p>
                          )}
                        </div>
                      </td>
                      {systems.map((sysId) => {
                        const cellVal = summary.metrics[row.key]?.[sysId];
                        return (
                          <td
                            key={sysId}
                            className="py-3 px-4 text-center whitespace-nowrap text-xs"
                          >
                            {formatMetricCell(cellVal, row.format)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p className="text-[11px] text-slate-500 italic px-1">
              * B0 baseline metrics for Impact, Provenance, and Decision
              Accuracy are reported as n/a (unstructured vector retrieval lacks
              rule tracing and dependency causal graphs).
            </p>
          </div>
        </div>
      )}

      {/* Evaluation Report Markdown Section - Rendered Independently */}
      <div className="space-y-3 pt-6 border-t border-slate-800">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-white tracking-tight flex items-center gap-2">
              <FileText className="w-4 h-4 text-indigo-400" />
              <span>Evaluation Report & Verification</span>
            </h3>
            <p className="text-xs text-slate-400">
              Full Markdown artifact generated by 'make eval' with formal
              Section H gate validation and executive findings.
            </p>
          </div>
          <button
            type="button"
            onClick={() => refetchReport()}
            disabled={isFetchingReport}
            className={
              'inline-flex items-center gap-1 text-[11px] text-slate-400 ' +
              'hover:text-indigo-400 transition disabled:opacity-50'
            }
          >
            <RefreshCw
              className={`w-3 h-3 ${isFetchingReport ? 'animate-spin' : ''}`}
            />
            <span>Reload report</span>
          </button>
        </div>

        <div
          className={
            'p-6 rounded-xl border border-slate-800 bg-slate-900/30 ' +
            'shadow-sm space-y-4'
          }
        >
          {reportLoading ? (
            <div className="py-12">
              <LoadingSpinner />
            </div>
          ) : reportIsError ? (
            <div
              className={
                'p-4 rounded-xl border border-rose-900/60 ' +
                'bg-rose-950/20 text-rose-300 flex items-center justify-between text-xs'
              }
            >
              <div className="flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
                <span>
                  Failed to load evaluation Markdown report:{' '}
                  {reportError instanceof Error
                    ? reportError.message
                    : 'Unknown error'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => refetchReport()}
                className={
                  'px-2.5 py-1 rounded bg-rose-900/40 hover:bg-rose-900/60 ' +
                  'text-rose-200 border border-rose-800 transition font-medium'
                }
              >
                Retry Report
              </button>
            </div>
          ) : !reportText ? (
            <div className="py-8 text-center text-xs text-slate-500 italic">
              No evaluation report content available.
            </div>
          ) : (
            <SafeMarkdownViewer content={reportText} />
          )}
        </div>
      </div>
    </div>
  );
}
