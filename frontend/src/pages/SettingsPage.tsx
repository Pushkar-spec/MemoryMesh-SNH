import React from 'react';
import {
  Settings,
  RefreshCw,
  Lock,
  Sliders,
  ToggleRight,
  ShieldCheck,
  Tags,
  Server,
} from 'lucide-react';
import { useCatalog } from '../api/hooks';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorState } from '../components/common/ErrorState';
import { EmptyState } from '../components/common/EmptyState';
import { ConfidenceBar } from '../components/common/ConfidenceBar';

interface ConfigMetaDef {
  label: string;
  desc: string;
}

const THRESHOLD_META: Record<string, ConfigMetaDef> = {
  min_extract_confidence: {
    label: 'Min Extract Confidence',
    desc: 'Claims below this extraction score are skipped (R-SKIP-LOWCONF)',
  },
  replace_margin: {
    label: 'Replace Margin',
    desc: 'Trust multiplier required to supersede an active memory (R-REPLACE)',
  },
  reject_ratio: {
    label: 'Reject Ratio',
    desc: 'Ratio below which low-trust conflicting claims are rejected (R-REJECT)',
  },
  revert_margin: {
    label: 'Revert Margin',
    desc: 'Stricter replace margin when reverting to a superseded value',
  },
  max_confidence: {
    label: 'Max Confidence',
    desc: 'Upper confidence ceiling after corroboration boosts',
  },
  review_penalty: {
    label: 'Review Penalty',
    desc: 'Confidence multiplier applied while needs_review is flagged',
  },
  stale_floor: {
    label: 'Stale Floor',
    desc: 'Effective confidence floor below which answers are marked stale',
  },
  dispute_autoresolve_ratio: {
    label: 'Dispute Auto-Resolve Ratio',
    desc: 'Ratio threshold for automatic dispute resolution',
  },
};

const ABLATION_META: Record<string, ConfigMetaDef> = {
  use_temporal: {
    label: 'Temporal Validity Windows',
    desc: 'Tracks valid-time intervals and as-of point-in-time queries',
  },
  use_trust: {
    label: 'Source Trust Weighting',
    desc: 'Applies source reliability scoring, corroboration, and rejection',
  },
  use_cardinality: {
    label: 'Attribute Cardinality Enforcement',
    desc: 'Enforces single-valued replacement vs multi-valued coexistence',
  },
  use_context: {
    label: 'Context Scope Isolation',
    desc: 'Separates memories across distinct environment or scope contexts',
  },
  use_propagation: {
    label: 'Dependency Impact Propagation',
    desc: 'Flags downstream dependent memories for review on upstream changes',
  },
};

const SENSITIVE_KEY_REGEX = new RegExp(
  '(api[-_]?key|apikey|secret|password|passwd|token|credential|' +
    'private[-_]?key|privatekey|access[-_]?key|signing[-_]?key|' +
    'encryption[-_]?key|client[-_]?key|bearer|authorization|' +
    '(?:^|[_-])auth(?:$|[_-])|auth[A-Z])',
  'i'
);

function isSensitiveKey(key: string): boolean {
  return SENSITIVE_KEY_REGEX.test(key.trim());
}

function formatReadableKey(key: string): string {
  return key
    .split('_')
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ');
}

function orderSafeEntries(
  record: Record<string, unknown> | undefined,
  canonicalMeta: Record<string, ConfigMetaDef>
): Array<{ key: string; label: string; desc: string; value: unknown }> {
  if (!record || typeof record !== 'object') return [];
  const safeEntries = Object.entries(record).filter(
    ([key]) => !isSensitiveKey(key)
  );
  const byKey = new Map(safeEntries);
  const ordered: Array<{
    key: string;
    label: string;
    desc: string;
    value: unknown;
  }> = [];

  for (const key of Object.keys(canonicalMeta)) {
    if (byKey.has(key)) {
      const meta = canonicalMeta[key];
      ordered.push({
        key,
        label: meta.label,
        desc: meta.desc,
        value: byKey.get(key),
      });
      byKey.delete(key);
    }
  }

  for (const [key, value] of byKey.entries()) {
    ordered.push({
      key,
      label: formatReadableKey(key),
      desc: '',
      value,
    });
  }

  return ordered;
}

function renderThresholdValue(value: unknown): React.JSX.Element {
  if (value === null || value === undefined || value === '') {
    return (
      <span className="text-slate-500 font-mono italic text-xs">Unset</span>
    );
  }
  if (typeof value === 'number') {
    if (isNaN(value)) {
      return (
        <span className="text-slate-500 font-mono italic text-xs">Unset</span>
      );
    }
    const roundedTwo = Math.round(value * 100) / 100;
    const formatted =
      roundedTwo === value ? value.toFixed(2) : value.toString();
    return (
      <span className="font-mono font-semibold text-indigo-300 text-xs">
        {formatted}
      </span>
    );
  }
  if (typeof value === 'boolean') {
    return (
      <span className="font-mono font-semibold text-slate-200 text-xs">
        {value ? 'true' : 'false'}
      </span>
    );
  }
  if (typeof value === 'string') {
    return (
      <span className="font-mono text-slate-200 text-xs">{value}</span>
    );
  }
  return (
    <span className="text-slate-500 font-mono italic text-xs">
      Unavailable
    </span>
  );
}

function renderAblationBadge(value: unknown): React.JSX.Element {
  if (value === true) {
    return (
      <span
        className={
          'px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ' +
          'bg-emerald-950/60 text-emerald-300 border-emerald-800/80'
        }
      >
        Enabled
      </span>
    );
  }
  if (value === false) {
    return (
      <span
        className={
          'px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ' +
          'bg-rose-950/60 text-rose-300 border-rose-800/80'
        }
      >
        Disabled
      </span>
    );
  }
  if (value === null || value === undefined || value === '') {
    return (
      <span
        className={
          'px-2.5 py-0.5 rounded-full text-[11px] font-mono italic border ' +
          'bg-slate-900 text-slate-400 border-slate-700'
        }
      >
        Unset
      </span>
    );
  }
  if (typeof value === 'string' || typeof value === 'number') {
    return (
      <span
        className={
          'px-2.5 py-0.5 rounded-full text-[11px] font-mono border ' +
          'bg-slate-800 text-slate-200 border-slate-700'
        }
      >
        {String(value)}
      </span>
    );
  }
  return (
    <span
      className={
        'px-2.5 py-0.5 rounded-full text-[11px] font-mono italic border ' +
        'bg-slate-900 text-slate-400 border-slate-700'
      }
    >
      Unavailable
    </span>
  );
}

interface SafeEntityEntry {
  name: string;
  type: string | null;
  aliases: string[];
}

function extractSafeEntities(
  rawEntities: Array<Record<string, unknown>> | undefined
): SafeEntityEntry[] {
  if (!Array.isArray(rawEntities)) return [];
  return rawEntities
    .filter((entry) => entry && typeof entry === 'object')
    .map((entry) => {
      const nameVal = !isSensitiveKey('name') ? entry.name : undefined;
      const typeVal = !isSensitiveKey('type') ? entry.type : undefined;
      const rawAliases = !isSensitiveKey('aliases')
        ? entry.aliases
        : undefined;
      const aliases = Array.isArray(rawAliases)
        ? rawAliases.filter((a): a is string => typeof a === 'string')
        : [];
      return {
        name:
          typeof nameVal === 'string' && nameVal.trim()
            ? nameVal
            : 'Unnamed Entity',
        type:
          typeof typeVal === 'string' && typeVal.trim() ? typeVal : null,
        aliases,
      };
    });
}

export function SettingsPage(): React.JSX.Element {
  const {
    data: catalog,
    isLoading,
    isError,
    error,
    refetch,
    isFetching,
  } = useCatalog();

  const thresholdEntries = React.useMemo(
    () => orderSafeEntries(catalog?.thresholds, THRESHOLD_META),
    [catalog?.thresholds]
  );

  const ablationEntries = React.useMemo(
    () => orderSafeEntries(catalog?.ablation, ABLATION_META),
    [catalog?.ablation]
  );

  const sources = React.useMemo(
    () => (Array.isArray(catalog?.sources) ? catalog.sources : []),
    [catalog?.sources]
  );

  const attributes = React.useMemo(
    () => (Array.isArray(catalog?.attributes) ? catalog.attributes : []),
    [catalog?.attributes]
  );

  const safeEntities = React.useMemo(
    () => extractSafeEntities(catalog?.entities),
    [catalog?.entities]
  );

  const isCatalogEmpty =
    !catalog ||
    (sources.length === 0 &&
      attributes.length === 0 &&
      thresholdEntries.length === 0 &&
      ablationEntries.length === 0 &&
      safeEntities.length === 0);

  const enabledAblationCount = ablationEntries.filter(
    (item) => item.value === true
  ).length;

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
            <Settings className="w-5 h-5 text-indigo-400" />
            <span>System Settings</span>
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Inspect read-only engine thresholds, source reliabilities, ablation
            flags, attribute schemas, and curated entity aliases.
          </p>
        </div>

        <div className="flex items-center gap-2 self-start sm:self-auto">
          <span
            className={
              'inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg ' +
              'bg-slate-900 border border-slate-800 text-[11px] font-medium ' +
              'text-slate-400'
            }
          >
            <Lock className="w-3 h-3 text-slate-400" />
            <span>Read-only</span>
          </span>
          <button
            type="button"
            onClick={() => refetch()}
            disabled={isFetching}
            className={
              'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg ' +
              'bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs ' +
              'font-medium border border-slate-700 transition disabled:opacity-50'
            }
            title="Refresh system configuration catalog"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${isFetching ? 'animate-spin' : ''}`}
            />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* Main Content */}
      {isLoading ? (
        <div className="py-20">
          <LoadingSpinner label="Loading system configuration..." />
        </div>
      ) : isError ? (
        <ErrorState
          title="Failed to load system settings"
          error={error}
          onRetry={() => refetch()}
        />
      ) : isCatalogEmpty ? (
        <EmptyState
          icon={Settings}
          title="No configuration catalog available"
          description="The backend returned an empty or unavailable configuration catalog."
          action={{
            label: 'Refresh settings',
            onClick: () => refetch(),
          }}
        />
      ) : (
        <div className="space-y-6">
          {/* Overview Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1">
              <span className="text-[11px] font-medium text-slate-400">
                Sources Configured
              </span>
              <p className="text-sm font-bold text-white font-mono">
                {sources.length}
              </p>
            </div>
            <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1">
              <span className="text-[11px] font-medium text-slate-400">
                Attributes Defined
              </span>
              <p className="text-sm font-bold text-white font-mono">
                {attributes.length}
              </p>
            </div>
            <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1">
              <span className="text-[11px] font-medium text-slate-400">
                Engine Thresholds
              </span>
              <p className="text-sm font-bold text-white font-mono">
                {thresholdEntries.length}
              </p>
            </div>
            <div className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1">
              <span className="text-[11px] font-medium text-slate-400">
                Ablation Flags Active
              </span>
              <p className="text-sm font-bold text-white font-mono">
                {enabledAblationCount} / {ablationEntries.length}
              </p>
            </div>
          </div>

          {/* Thresholds & Ablation Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Section 1: Engine Thresholds */}
            <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <Sliders className="w-4 h-4 text-indigo-400" />
                  <span>Engine Thresholds</span>
                </h3>
                <span className="text-[11px] font-mono text-slate-500">
                  engine.yaml
                </span>
              </div>

              {thresholdEntries.length === 0 ? (
                <p className="text-xs text-slate-500 italic py-4 text-center">
                  No engine thresholds reported.
                </p>
              ) : (
                <div className="divide-y divide-slate-800/60">
                  {thresholdEntries.map((item) => (
                    <div
                      key={item.key}
                      className="py-2.5 flex items-start justify-between gap-4"
                    >
                      <div className="space-y-0.5 min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-xs font-semibold text-slate-200">
                            {item.label}
                          </span>
                          <span className="text-[10px] font-mono text-slate-500">
                            {item.key}
                          </span>
                        </div>
                        {item.desc && (
                          <p className="text-[11px] text-slate-400">
                            {item.desc}
                          </p>
                        )}
                      </div>
                      <div className="shrink-0 pt-0.5">
                        {renderThresholdValue(item.value)}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>

            {/* Section 2: Ablation Flags */}
            <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <ToggleRight className="w-4 h-4 text-indigo-400" />
                  <span>Ablation Flags</span>
                </h3>
                <span className="text-[11px] font-mono text-slate-500">
                  Policy Toggles
                </span>
              </div>

              {ablationEntries.length === 0 ? (
                <p className="text-xs text-slate-500 italic py-4 text-center">
                  No ablation flags reported.
                </p>
              ) : (
                <div className="divide-y divide-slate-800/60">
                  {ablationEntries.map((item) => (
                    <div
                      key={item.key}
                      className="py-2.5 flex items-start justify-between gap-4"
                    >
                      <div className="space-y-0.5 min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-xs font-semibold text-slate-200">
                            {item.label}
                          </span>
                          <span className="text-[10px] font-mono text-slate-500">
                            {item.key}
                          </span>
                        </div>
                        {item.desc && (
                          <p className="text-[11px] text-slate-400">
                            {item.desc}
                          </p>
                        )}
                      </div>
                      <div className="shrink-0 pt-0.5">
                        {renderAblationBadge(item.value)}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>

          {/* Section 3: Source Reliabilities */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-indigo-400" />
                <span>Source Reliabilities</span>
              </h3>
              <span className="text-[11px] font-mono text-slate-500">
                sources.yaml ({sources.length})
              </span>
            </div>

            {sources.length === 0 ? (
              <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/40 text-center">
                <p className="text-xs text-slate-500 italic">
                  No sources configured.
                </p>
              </div>
            ) : (
              <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/40">
                <table className="w-full text-left text-xs">
                  <thead
                    className={
                      'bg-slate-950/80 border-b border-slate-800 ' +
                      'text-slate-400 font-medium'
                    }
                  >
                    <tr>
                      <th className="py-3 px-4">Source</th>
                      <th className="py-3 px-4">Type</th>
                      <th className="py-3 px-4 min-w-[180px]">Reliability</th>
                      <th className="py-3 px-4">Notes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {sources.map((src) => (
                      <tr
                        key={src.id}
                        className="hover:bg-slate-800/30 transition"
                      >
                        <td className="py-3 px-4">
                          <div className="space-y-0.5">
                            <span className="font-semibold text-slate-200 block">
                              {src.name}
                            </span>
                            <span className="font-mono text-[11px] text-slate-500">
                              {src.id}
                            </span>
                          </div>
                        </td>
                        <td className="py-3 px-4 whitespace-nowrap">
                          <span
                            className={
                              'px-2 py-0.5 rounded text-[11px] font-mono ' +
                              'bg-slate-800 text-slate-300 border border-slate-700 capitalize'
                            }
                          >
                            {src.type}
                          </span>
                        </td>
                        <td className="py-3 px-4">
                          {typeof src.reliability === 'number' &&
                          !isNaN(src.reliability) ? (
                            <ConfidenceBar score={src.reliability} />
                          ) : (
                            <span className="text-slate-500 font-mono italic">
                              Unset
                            </span>
                          )}
                        </td>
                        <td className="py-3 px-4 text-slate-400">
                          {src.notes && src.notes.trim() ? (
                            <span>{src.notes}</span>
                          ) : (
                            <span className="text-slate-500 italic">
                              No notes
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Section 4: Attribute Catalog */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <Tags className="w-4 h-4 text-indigo-400" />
                <span>Attribute Catalog</span>
              </h3>
              <span className="text-[11px] font-mono text-slate-500">
                attributes.yaml ({attributes.length})
              </span>
            </div>

            {attributes.length === 0 ? (
              <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/40 text-center">
                <p className="text-xs text-slate-500 italic">
                  No attribute definitions configured.
                </p>
              </div>
            ) : (
              <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/40">
                <table className="w-full text-left text-xs">
                  <thead
                    className={
                      'bg-slate-950/80 border-b border-slate-800 ' +
                      'text-slate-400 font-medium'
                    }
                  >
                    <tr>
                      <th className="py-3 px-4 min-w-[200px]">
                        Attribute & Description
                      </th>
                      <th className="py-3 px-4">Cardinality</th>
                      <th className="py-3 px-4">Value Type</th>
                      <th className="py-3 px-4">Half-Life</th>
                      <th className="py-3 px-4">Allowed Values & Aliases</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {attributes.map((attr) => {
                      const allowed = Array.isArray(attr.allowed_values)
                        ? attr.allowed_values
                        : [];
                      const aliases = Array.isArray(attr.aliases)
                        ? attr.aliases
                        : [];
                      const hasHalfLife =
                        attr.half_life_days !== null &&
                        attr.half_life_days !== undefined &&
                        !isNaN(attr.half_life_days);

                      return (
                        <tr
                          key={attr.attribute}
                          className="hover:bg-slate-800/30 transition"
                        >
                          <td className="py-3 px-4">
                            <div className="space-y-0.5">
                              <span className="font-mono font-semibold text-indigo-300 block">
                                {attr.attribute}
                              </span>
                              <p className="text-[11px] text-slate-400">
                                {attr.description || (
                                  <span className="italic text-slate-500">
                                    No description
                                  </span>
                                )}
                              </p>
                            </div>
                          </td>
                          <td className="py-3 px-4 whitespace-nowrap">
                            <span
                              className={
                                'px-2 py-0.5 rounded text-[11px] font-mono border ' +
                                (attr.cardinality === 'multi'
                                  ? 'bg-cyan-950/60 text-cyan-300 border-cyan-800/80'
                                  : 'bg-slate-800 text-slate-300 border-slate-700')
                              }
                            >
                              {attr.cardinality}
                            </span>
                          </td>
                          <td className="py-3 px-4 whitespace-nowrap">
                            <span
                              className={
                                'px-2 py-0.5 rounded text-[11px] font-mono ' +
                                'bg-slate-800 text-slate-300 border border-slate-700'
                              }
                            >
                              {attr.value_type}
                            </span>
                          </td>
                          <td className="py-3 px-4 whitespace-nowrap">
                            {hasHalfLife ? (
                              <span className="font-mono text-slate-200">
                                {attr.half_life_days} days
                              </span>
                            ) : (
                              <span className="text-slate-500 italic">
                                No decay (unset)
                              </span>
                            )}
                          </td>
                          <td className="py-3 px-4">
                            {allowed.length === 0 && aliases.length === 0 ? (
                              <span className="text-slate-500 italic">None</span>
                            ) : (
                              <div className="space-y-1.5">
                                {allowed.length > 0 && (
                                  <div className="flex flex-wrap items-center gap-1">
                                    <span className="text-[10px] uppercase text-slate-500 mr-1">
                                      Values:
                                    </span>
                                    {allowed.map((v) => (
                                      <span
                                        key={v}
                                        className={
                                          'px-1.5 py-0.5 rounded text-[10px] font-mono ' +
                                          'bg-indigo-950/60 text-indigo-300 ' +
                                          'border border-indigo-800/60'
                                        }
                                      >
                                        {v}
                                      </span>
                                    ))}
                                  </div>
                                )}
                                {aliases.length > 0 && (
                                  <div className="flex flex-wrap items-center gap-1">
                                    <span className="text-[10px] uppercase text-slate-500 mr-1">
                                      Aliases:
                                    </span>
                                    {aliases.map((al) => (
                                      <span
                                        key={al}
                                        className={
                                          'px-1.5 py-0.5 rounded text-[10px] font-mono ' +
                                          'bg-slate-800 text-slate-300 border border-slate-700'
                                        }
                                      >
                                        {al}
                                      </span>
                                    ))}
                                  </div>
                                )}
                              </div>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Section 5: Curated Entity Aliases */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <Server className="w-4 h-4 text-indigo-400" />
                <span>Curated Entity Aliases</span>
              </h3>
              <span className="text-[11px] font-mono text-slate-500">
                entities.yaml ({safeEntities.length})
              </span>
            </div>

            {safeEntities.length === 0 ? (
              <div className="p-6 rounded-xl border border-slate-800 bg-slate-900/40 text-center">
                <p className="text-xs text-slate-500 italic">
                  No curated entity aliases configured.
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {safeEntities.map((ent, idx) => (
                  <div
                    key={`${ent.name}-${idx}`}
                    className={
                      'p-4 rounded-xl border border-slate-800 bg-slate-900/40 ' +
                      'space-y-2.5'
                    }
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-slate-100">
                        {ent.name}
                      </span>
                      {ent.type ? (
                        <span
                          className={
                            'px-2 py-0.5 rounded text-[10px] font-mono ' +
                            'bg-slate-800 text-slate-300 border border-slate-700'
                          }
                        >
                          {ent.type}
                        </span>
                      ) : (
                        <span className="text-[11px] text-slate-500 italic">
                          Unset
                        </span>
                      )}
                    </div>

                    {ent.aliases.length === 0 ? (
                      <p className="text-[11px] text-slate-500 italic">
                        No aliases
                      </p>
                    ) : (
                      <div className="flex flex-wrap gap-1.5">
                        {ent.aliases.map((alias) => (
                          <span
                            key={alias}
                            className={
                              'px-2 py-0.5 rounded text-[11px] font-mono ' +
                              'bg-slate-950 text-slate-300 border border-slate-800'
                            }
                          >
                            {alias}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
