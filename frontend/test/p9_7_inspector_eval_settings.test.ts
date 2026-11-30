import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { register } from 'node:module';
import { api } from '../src/api/client.ts';

// Register ESM resolution hook for extensionless imports in src/ (built-in Node module)
register(new URL('./loader.mjs', import.meta.url).href);

// Import the actual exported queryKeys directly from hooks.ts
const { queryKeys } = await import('../src/api/hooks.ts');

// ---------------------------------------------------------------------------
// Unit Tests for P9.7 Client Infrastructure and Query Key Conventions
// ---------------------------------------------------------------------------

test('getEvalReport: requests /api/eval/latest/report with markdown accept header', async () => {
  const originalFetch = globalThis.fetch;
  let requestedUrl = '';
  let requestedHeaders: Record<string, string> = {};

  const mockMarkdownContent = '# Evaluation Report\n\nComparison of B0 vs MM.\n';

  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    requestedUrl = String(input);
    requestedHeaders = (init?.headers as Record<string, string>) || {};

    return new Response(mockMarkdownContent, {
      status: 200,
      headers: {
        'content-type': 'text/markdown; charset=utf-8',
      },
    });
  }) as typeof fetch;

  try {
    const reportText = await api.getEvalReport();

    // 1. Proves URL is corrected to /api/eval/latest/report (not /api/eval/report)
    assert.match(
      requestedUrl,
      /\/api\/eval\/latest\/report$/,
      `URL ${requestedUrl} must end with /api/eval/latest/report`
    );

    // 2. Proves Accept header requests text/markdown
    assert.match(
      requestedHeaders.Accept || '',
      /text\/markdown/,
      'Accept header must prioritize text/markdown'
    );

    // 3. Proves response is returned as Markdown string rather than parsed as JSON
    assert.equal(reportText, mockMarkdownContent);
    assert.equal(typeof reportText, 'string');
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('getEvalSummary: requests /api/eval/latest and parses JSON response', async () => {
  const originalFetch = globalThis.fetch;
  let requestedUrl = '';

  const mockSummary = {
    run_id: 'test_run_123',
    created_at: '2026-11-21T12:00:00Z',
    mode: 'all',
    systems: [
      'B0 (naive RAG)',
      'MM (structured)',
      'MM (engine-only)',
      'MM (e2e)',
    ],
    metrics: {
      current_accuracy: {
        'B0 (naive RAG)': 0.58,
        'MM (structured)': 1.0,
        'MM (engine-only)': 1.0,
        'MM (e2e)': 0.85,
      },
    },
    scenarios: 51,
    questions: 111,
  };

  globalThis.fetch = (async (input: string | URL | Request) => {
    requestedUrl = String(input);
    return new Response(JSON.stringify(mockSummary), {
      status: 200,
      headers: {
        'content-type': 'application/json',
      },
    });
  }) as typeof fetch;

  try {
    const summary = await api.getEvalSummary();

    assert.match(
      requestedUrl,
      /\/api\/eval\/latest$/,
      `URL ${requestedUrl} must end with /api/eval/latest`
    );
    assert.equal(summary.run_id, 'test_run_123');
    assert.equal(summary.systems.length, 4);
    assert.equal(summary.metrics.current_accuracy['MM (structured)'], 1.0);
    assert.equal(summary.metrics.current_accuracy['MM (e2e)'], 0.85);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('getLLMCalls: serializes filters into query parameters', async () => {
  const originalFetch = globalThis.fetch;
  let requestedUrl = '';

  globalThis.fetch = (async (input: string | URL | Request) => {
    requestedUrl = String(input);
    return new Response(JSON.stringify([]), {
      status: 200,
      headers: {
        'content-type': 'application/json',
      },
    });
  }) as typeof fetch;

  try {
    await api.getLLMCalls({
      prompt_id: 'classify_relation',
      status: 'cache_hit',
      limit: 25,
      offset: 50,
    });

    assert.match(requestedUrl, /\/api\/llm\/calls\?/);
    assert.match(requestedUrl, /prompt_id=classify_relation/);
    assert.match(requestedUrl, /status=cache_hit/);
    assert.match(requestedUrl, /limit=25/);
    assert.match(requestedUrl, /offset=50/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('queryKeys: evalSummary and evalReport have stable constant keys', () => {
  assert.deepEqual(queryKeys.evalSummary, ['evalSummary']);
  assert.deepEqual(queryKeys.evalReport, ['evalReport']);
});

test('queryKeys: actual exported llmCalls factory generates distinct keys for filters', () => {
  // Test actual exported queryKeys.llmCalls directly from hooks.ts
  const keyEmpty = queryKeys.llmCalls();
  const keyWithPrompt = queryKeys.llmCalls({ prompt_id: 'extract_claims' });
  const keyWithError = queryKeys.llmCalls({
    prompt_id: 'extract_claims',
    status: 'error',
  });
  const keyWithDifferentPrompt = queryKeys.llmCalls({
    prompt_id: 'compose_answer',
    status: 'error',
  });
  const keyWithLimit = queryKeys.llmCalls({
    prompt_id: 'extract_claims',
    status: 'error',
    limit: 25,
  });
  const keyWithOffset = queryKeys.llmCalls({
    prompt_id: 'extract_claims',
    status: 'error',
    limit: 25,
    offset: 50,
  });

  // Verify structure of keys
  assert.deepEqual(keyEmpty, ['llmCalls', undefined]);
  assert.deepEqual(keyWithPrompt, ['llmCalls', { prompt_id: 'extract_claims' }]);
  assert.deepEqual(keyWithError, [
    'llmCalls',
    { prompt_id: 'extract_claims', status: 'error' },
  ]);

  // Verify identical filter combinations produce equivalent keys
  const duplicateKey = queryKeys.llmCalls({
    prompt_id: 'extract_claims',
    status: 'error',
    limit: 25,
    offset: 50,
  });
  assert.deepEqual(keyWithOffset, duplicateKey);

  // Verify distinct filter combinations produce distinct keys
  assert.notDeepEqual(keyWithPrompt, keyWithError);
  assert.notDeepEqual(keyWithError, keyWithDifferentPrompt);
  assert.notDeepEqual(keyWithError, keyWithLimit);
  assert.notDeepEqual(keyWithLimit, keyWithOffset);
});

test(
  'supplementary structural check: hooks.ts exports signatures and protects queryKey',
  () => {
    // Supplementary static check ensuring exported signatures and queryKey/queryFn protection
    const hooksFile = path.resolve('src/api/hooks.ts');
    const content = fs.readFileSync(hooksFile, 'utf-8');

    // Verify exported hook declarations
    assert.match(content, /export function useLLMCalls\(/);
    assert.match(content, /export function useEvalSummary\(/);
    assert.match(content, /export function useEvalReport\(/);

    // Verify queryKey and queryFn are specified after ...options to protect from runtime override
    assert.match(
      content,
      /useLLMCalls[\s\S]*?\.\.\.options[\s\S]*?queryKey:\s*queryKeys\.llmCalls/
    );
    assert.match(
      content,
      /useEvalSummary[\s\S]*?\.\.\.options[\s\S]*?queryKey:\s*queryKeys\.evalSummary/
    );
    assert.match(
      content,
      /useEvalReport[\s\S]*?\.\.\.options[\s\S]*?queryKey:\s*queryKeys\.evalReport/
    );
  }
);

// ---------------------------------------------------------------------------
// Unit & Integration Tests for P9.7 Step 2: LLM Inspector Page
// ---------------------------------------------------------------------------

import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

const { LLMStatusBadge, LLMCallDetailModal } = await import(
  '../src/components/inspector/LLMCallDetailModal.tsx'
);
const { InspectorPage } = await import('../src/pages/InspectorPage.tsx');

const SAMPLE_CALL = {
  id: 'call-sample-001',
  timestamp: '2026-11-21T10:00:00Z',
  prompt_id: 'extract_claims',
  provider: 'ollama',
  model: 'mistral-7b',
  prompt_summary: 'Extract entity claims from message text',
  response_raw: '{"claims": [{"subject": "Server A", "attribute": "status"}]}',
  parsed_json: { claims: [{ subject: 'Server A', attribute: 'status' }] },
  latency_ms: 320,
  status: 'cache_hit' as const,
  error: null,
};

const ERROR_CALL = {
  id: 'call-sample-002',
  timestamp: '2026-11-21T10:05:00Z',
  prompt_id: 'classify_relation',
  provider: 'openai',
  model: 'gpt-4o',
  prompt_summary: 'Classify contradiction between memories',
  response_raw: '',
  parsed_json: null,
  latency_ms: 5000,
  status: 'error' as const,
  error: 'Provider connection timeout after 5000ms',
};

test('inspector: formatLatency and formatUtcDateTime format call records accurately', async () => {
  const { formatLatency, formatUtcDateTime } = await import('../src/lib/format.ts');

  // Latency formatting
  assert.equal(formatLatency(0), '0ms');
  assert.equal(formatLatency(250), '250ms');
  assert.equal(formatLatency(1500), '1.50s');
  assert.equal(formatLatency(null), '—');
  assert.equal(formatLatency(undefined), '—');

  // UTC datetime formatting
  const formatted = formatUtcDateTime('2026-11-21T14:30:00Z');
  assert.match(formatted, /2026-11-21/);
  assert.match(formatted, /14:30/);
});

test('inspector: LLMStatusBadge renders distinct styles for all 4 canonical statuses', () => {
  // 1. cache_hit: cyan styling with Zap icon
  const cacheHitHtml = renderToStaticMarkup(
    React.createElement(LLMStatusBadge, { status: 'cache_hit' })
  );
  assert.match(cacheHitHtml, /Cache Hit/);
  assert.match(cacheHitHtml, /bg-cyan-950/);
  assert.match(cacheHitHtml, /text-cyan-300/);

  // 2. success: emerald styling
  const successHtml = renderToStaticMarkup(
    React.createElement(LLMStatusBadge, { status: 'success' })
  );
  assert.match(successHtml, /Success/);
  assert.match(successHtml, /bg-emerald-950/);

  // 3. retry: amber styling
  const retryHtml = renderToStaticMarkup(
    React.createElement(LLMStatusBadge, { status: 'retry' })
  );
  assert.match(retryHtml, /Retry/);
  assert.match(retryHtml, /bg-amber-950/);

  // 4. error: rose styling
  const errorHtml = renderToStaticMarkup(
    React.createElement(LLMStatusBadge, { status: 'error' })
  );
  assert.match(errorHtml, /Error/);
  assert.match(errorHtml, /bg-rose-950/);
});

test(
  'inspector: LLMCallDetailModal renders all fields, parsed JSON, and handles error states',
  () => {
  // 1. Closed state: call is null -> renders nothing
  const closedHtml = renderToStaticMarkup(
    React.createElement(LLMCallDetailModal, { call: null, onClose: () => {} })
  );
  assert.equal(closedHtml, '');

  // 2. Open state with successful structured output
  const openHtml = renderToStaticMarkup(
    React.createElement(LLMCallDetailModal, { call: SAMPLE_CALL, onClose: () => {} })
  );
  assert.match(openHtml, /call-sample-001/);
  assert.match(openHtml, /extract_claims/);
  assert.match(openHtml, /Cache Hit/);
  assert.match(openHtml, /ollama/);
  assert.match(openHtml, /mistral-7b/);
  assert.match(openHtml, /320ms/);
  assert.match(openHtml, /Extract entity claims from message text/);
  assert.match(openHtml, /&quot;subject&quot;: &quot;Server A&quot;/);
  assert.match(openHtml, /&quot;attribute&quot;: &quot;status&quot;/);
  // Error banner must NOT be rendered when error is null
  assert.ok(!openHtml.includes('Error Information'));

  // 3. Open state with error
  const errorHtml = renderToStaticMarkup(
    React.createElement(LLMCallDetailModal, { call: ERROR_CALL, onClose: () => {} })
  );
  assert.match(errorHtml, /call-sample-002/);
  assert.match(errorHtml, /Error Information/);
  assert.match(errorHtml, /Provider connection timeout after 5000ms/);
  assert.match(errorHtml, /No structured JSON payload recorded/);
});

test('inspector: InspectorPage renders loading, empty, and populated table states', () => {
  // Helper to wrap InspectorPage in QueryClientProvider
  const renderPage = (queryClient: QueryClient) => {
    return renderToStaticMarkup(
      React.createElement(
        QueryClientProvider,
        { client: queryClient },
        React.createElement(InspectorPage)
      )
    );
  };

  // 1. Loading state: empty cache -> useQuery returns isLoading: true
  const loadingClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const loadingHtml = renderPage(loadingClient);
  assert.match(loadingHtml, /Loading LLM calls\.\.\./);
  assert.match(loadingHtml, /animate-spin/);

  // 2. Empty state: query returns empty list
  const emptyClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  emptyClient.setQueryData(['llmCalls', { limit: 25, offset: 0 }], []);
  const emptyHtml = renderPage(emptyClient);
  assert.match(emptyHtml, /No Recorded LLM Calls/);
  assert.match(emptyHtml, /The LLM provider call log is currently empty/);

  // 3. Populated state: query returns records -> renders table
  const populatedClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  populatedClient.setQueryData(
    ['llmCalls', { limit: 25, offset: 0 }],
    [SAMPLE_CALL, ERROR_CALL]
  );
  const tableHtml = renderPage(populatedClient);
  assert.match(tableHtml, /extract_claims/);
  assert.match(tableHtml, /ollama/);
  assert.match(tableHtml, /mistral-7b/);
  assert.match(tableHtml, /320ms/);
  assert.match(tableHtml, /Cache Hit/);
  assert.match(tableHtml, /Extract entity claims from message text/);
  assert.match(tableHtml, /classify_relation/);
  assert.match(tableHtml, /openai/);
  assert.match(tableHtml, /gpt-4o/);
  assert.match(tableHtml, /5\.00s/);
  assert.match(tableHtml, /Error/);
  assert.match(tableHtml, /Showing 1–2 records/);
  assert.match(tableHtml, /Previous/);
  assert.match(tableHtml, /Next/);
});

test('inspector: query layer and state transitions compile correct parameters', async () => {
  // Simulate the InspectorPage filter state transitions and verify parameters
  // passed to the query layer / api.getLLMCalls
  const capturedCalls: Array<{
    prompt_id?: string;
    status?: string;
    limit?: number;
    offset?: number;
  }> = [];

  const originalGetLLMCalls = api.getLLMCalls;
  api.getLLMCalls = async (options) => {
    capturedCalls.push(options || {});
    return [SAMPLE_CALL];
  };

  try {
    // Controller simulating InspectorPage filter & pagination state workflow
    let promptFilter = '';
    let statusFilter = '';
    let limit = 25;
    let offset = 0;

    const compileParams = () => ({
      prompt_id: promptFilter || undefined,
      status: statusFilter || undefined,
      limit,
      offset,
    });

    // 1. Initial page load
    await api.getLLMCalls(compileParams());
    assert.deepEqual(capturedCalls[0], {
      prompt_id: undefined,
      status: undefined,
      limit: 25,
      offset: 0,
    });

    // 2. User selects prompt filter: 'extract_claims' -> resets offset to 0
    promptFilter = 'extract_claims';
    offset = 0;
    await api.getLLMCalls(compileParams());
    assert.deepEqual(capturedCalls[1], {
      prompt_id: 'extract_claims',
      status: undefined,
      limit: 25,
      offset: 0,
    });

    // 3. User selects status filter: 'cache_hit' -> resets offset to 0
    statusFilter = 'cache_hit';
    offset = 0;
    await api.getLLMCalls(compileParams());
    assert.deepEqual(capturedCalls[2], {
      prompt_id: 'extract_claims',
      status: 'cache_hit',
      limit: 25,
      offset: 0,
    });

    // 4. User navigates to next page -> offset increments by limit (25)
    offset += limit;
    await api.getLLMCalls(compileParams());
    assert.deepEqual(capturedCalls[3], {
      prompt_id: 'extract_claims',
      status: 'cache_hit',
      limit: 25,
      offset: 25,
    });

    // 5. User changes limit to 50 -> resets offset to 0
    limit = 50;
    offset = 0;
    await api.getLLMCalls(compileParams());
    assert.deepEqual(capturedCalls[4], {
      prompt_id: 'extract_claims',
      status: 'cache_hit',
      limit: 50,
      offset: 0,
    });

    // 6. User clicks reset filters -> resets all filters and offset
    promptFilter = '';
    statusFilter = '';
    offset = 0;
    await api.getLLMCalls(compileParams());
    assert.deepEqual(capturedCalls[5], {
      prompt_id: undefined,
      status: undefined,
      limit: 50,
      offset: 0,
    });
  } finally {
    api.getLLMCalls = originalGetLLMCalls;
  }
});

test('inspector: modal open/close selection workflow updates detail view', () => {
  // Workflow state simulating InspectorPage modal selection
  let selectedCall: typeof SAMPLE_CALL | null = null;

  const renderModal = () =>
    renderToStaticMarkup(
      React.createElement(LLMCallDetailModal, {
        call: selectedCall,
        onClose: () => {
          selectedCall = null;
        },
      })
    );

  // 1. Initial state: modal is closed
  assert.equal(renderModal(), '');

  // 2. User clicks 'Inspect' on first row -> modal opens with SAMPLE_CALL
  selectedCall = SAMPLE_CALL;
  const openHtml = renderModal();
  assert.match(openHtml, /call-sample-001/);
  assert.match(openHtml, /extract_claims/);
  assert.match(openHtml, /Cache Hit/);

  // 3. User closes modal -> modal returns to closed state
  selectedCall = null;
  assert.equal(renderModal(), '');
});

// ---------------------------------------------------------------------------
// Real React DOM Interaction Tests via happy-dom & createRoot / act
// ---------------------------------------------------------------------------

import { GlobalWindow } from 'happy-dom';
import { createRoot } from 'react-dom/client';
import { act } from 'react';

const GLOBAL_KEYS = [
  'window',
  'document',
  'navigator',
  'Event',
  'MouseEvent',
  'HTMLElement',
  'HTMLSelectElement',
  'HTMLButtonElement',
  'Node',
  'IS_REACT_ACT_ENVIRONMENT',
] as const;

interface DOMEnvironment {
  window: GlobalWindow;
  teardownDOM: () => Promise<void>;
}

function setupDOM(): DOMEnvironment {
  const originalDescriptors = new Map<string, PropertyDescriptor | undefined>();
  for (const key of GLOBAL_KEYS) {
    originalDescriptors.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
  }

  const window = new GlobalWindow();
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  globalThis.window = window as unknown as Window & typeof globalThis;
  globalThis.document = window.document as unknown as Document;
  Object.defineProperty(globalThis, 'navigator', {
    value: window.navigator,
    writable: true,
    configurable: true,
  });
  globalThis.Event = window.Event as unknown as typeof Event;
  globalThis.MouseEvent = window.MouseEvent as unknown as typeof MouseEvent;
  globalThis.HTMLElement = window.HTMLElement as unknown as typeof HTMLElement;
  globalThis.HTMLSelectElement =
    window.HTMLSelectElement as unknown as typeof HTMLSelectElement;
  globalThis.HTMLButtonElement =
    window.HTMLButtonElement as unknown as typeof HTMLButtonElement;
  globalThis.Node = window.Node as unknown as typeof Node;

  const teardownDOM = async () => {
    try {
      const winAny = window as unknown as {
        happyDOM?: { close: () => Promise<void> };
        close?: () => void;
      };
      if (typeof winAny.happyDOM?.close === 'function') {
        await winAny.happyDOM.close();
      } else if (typeof winAny.close === 'function') {
        winAny.close();
      }
    } finally {
      for (const key of GLOBAL_KEYS) {
        const desc = originalDescriptors.get(key);
        if (desc) {
          Object.defineProperty(globalThis, key, desc);
        } else {
          delete (globalThis as Record<string, unknown>)[key];
        }
      }
    }
  };

  return { window, teardownDOM };
}

function mountInspector(queryClient: QueryClient) {
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  act(() => {
    root.render(
      React.createElement(
        QueryClientProvider,
        { client: queryClient },
        React.createElement(InspectorPage)
      )
    );
  });
  return {
    container,
    unmount: () => {
      act(() => {
        root.unmount();
      });
      container.remove();
    },
  };
}

async function waitFor(
  predicate: () => boolean | void,
  timeoutMs = 2000,
  intervalMs = 20
): Promise<void> {
  const start = Date.now();
  let lastErr: unknown;
  while (Date.now() - start < timeoutMs) {
    try {
      if (predicate() !== false) return;
    } catch (err) {
      lastErr = err;
    }
    await act(async () => {
      await new Promise((r) => setTimeout(r, intervalMs));
    });
  }
  if (lastErr) throw lastErr;
  const result = predicate();
  if (result === false) {
    throw new Error(`Condition timed out after ${timeoutMs}ms`);
  }
}

test(
  'DOM interaction: prompt, status, and limit filters invoke handlers and update params',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const capturedOptions: Array<{
    prompt_id?: string;
    status?: string;
    limit?: number;
    offset?: number;
  }> = [];

  const originalGetLLMCalls = api.getLLMCalls;
  api.getLLMCalls = async (opts) => {
    capturedOptions.push(opts || {});
    return [SAMPLE_CALL];
  };

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['llmCalls', { limit: 25, offset: 0 }], [SAMPLE_CALL]);

  try {
    const { container, unmount } = mountInspector(queryClient);
    unmountComponent = unmount;

    // 1. Prompt filter change event
    const promptSelect = container.querySelector('#prompt-select') as HTMLSelectElement;
    assert.ok(promptSelect, 'Prompt select element must exist in DOM');

    act(() => {
      promptSelect.value = 'extract_claims';
      promptSelect.dispatchEvent(new Event('change', { bubbles: true }));
    });

    assert.equal(promptSelect.value, 'extract_claims');
    const lastPromptOpt = capturedOptions[capturedOptions.length - 1];
    assert.equal(lastPromptOpt.prompt_id, 'extract_claims');

    // 2. Status filter change event (testing cache_hit)
    const statusSelect = container.querySelector('#status-select') as HTMLSelectElement;
    assert.ok(statusSelect, 'Status select element must exist in DOM');

    act(() => {
      statusSelect.value = 'cache_hit';
      statusSelect.dispatchEvent(new Event('change', { bubbles: true }));
    });

    assert.equal(statusSelect.value, 'cache_hit');
    const lastStatusOpt = capturedOptions[capturedOptions.length - 1];
    assert.equal(lastStatusOpt.status, 'cache_hit');

    // 3. Page size change event
    const limitSelect = container.querySelector('#limit-select') as HTMLSelectElement;
    assert.ok(limitSelect, 'Limit select element must exist in DOM');

    act(() => {
      limitSelect.value = '50';
      limitSelect.dispatchEvent(new Event('change', { bubbles: true }));
    });

    assert.equal(limitSelect.value, '50');
    const lastLimitOpt = capturedOptions[capturedOptions.length - 1];
    assert.equal(lastLimitOpt.limit, 50);
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        api.getLLMCalls = originalGetLLMCalls;
      } finally {
        await teardownDOM();
      }
    }
  }
});

test(
  'DOM interaction: pagination controls and filter reset invoke component handlers',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const capturedOptions: Array<{
    prompt_id?: string;
    status?: string;
    limit?: number;
    offset?: number;
  }> = [];

  const originalGetLLMCalls = api.getLLMCalls;
  api.getLLMCalls = async (opts) => {
    capturedOptions.push(opts || {});
    // Return 25 records to enable Next button
    return Array.from({ length: 25 }, (_, i) => ({
      ...SAMPLE_CALL,
      id: `call-batch-${(opts?.offset || 0) + i}`,
      prompt_id: opts?.prompt_id || 'extract_claims',
    }));
  };

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 0 } },
  });
  const mockBatch = Array.from({ length: 25 }, (_, i) => ({
    ...SAMPLE_CALL,
    id: `call-batch-${i}`,
  }));
  // Only pre-populate page 1 key to establish initial populated table
  // Do not pre-populate page 2 to verify asynchronous request
  queryClient.setQueryData(['llmCalls', { limit: 25, offset: 0 }], mockBatch);

  try {
    const { container, unmount } = mountInspector(queryClient);
    unmountComponent = unmount;

    // Verify initial pagination state in DOM
    assert.match(container.textContent || '', /Showing 1–25 records/);

    // 1. Click Next button via DOM
    const buttons = Array.from(container.querySelectorAll('button'));
    const nextBtn = buttons.find((b) => b.textContent?.includes('Next')) as HTMLButtonElement;
    assert.ok(nextBtn, 'Next button must exist in DOM');
    assert.equal(nextBtn.disabled, false);

    act(() => {
      nextBtn.click();
    });

    // Wait for async React Query request for page 2
    await waitFor(() => {
      const page2Opt = capturedOptions.find(
        (o) => o.offset === 25 && o.limit === 25
      );
      assert.ok(page2Opt, 'api.getLLMCalls must be called with offset: 25 and limit: 25');
    });

    // Verify observable DOM updates to page 2 (Showing 26–50)
    await waitFor(() => {
      assert.match(container.textContent || '', /Showing 26–50 records/);
    });

    // 2. Click Previous button via DOM
    const updatedButtons = Array.from(container.querySelectorAll('button'));
    const prevBtn = updatedButtons.find((b) =>
      b.textContent?.includes('Previous')
    ) as HTMLButtonElement;
    assert.ok(prevBtn, 'Previous button must exist in DOM');
    assert.equal(prevBtn.disabled, false);

    act(() => {
      prevBtn.click();
    });

    // Verify observable DOM updates back to page 1 and disables Previous
    await waitFor(() => {
      assert.match(container.textContent || '', /Showing 1–25 records/);
      assert.equal(prevBtn.disabled, true);
    });

    // 3. Apply prompt filter
    const promptSelect = container.querySelector('#prompt-select') as HTMLSelectElement;
    act(() => {
      promptSelect.value = 'parse_query';
      promptSelect.dispatchEvent(new Event('change', { bubbles: true }));
    });
    assert.equal(promptSelect.value, 'parse_query');

    // Wait for prompt filter request
    await waitFor(() => {
      const filterOpt = capturedOptions.find((o) => o.prompt_id === 'parse_query');
      assert.ok(filterOpt, 'api.getLLMCalls must be called with prompt_id: parse_query');
    });

    // Reset filters button is now visible in DOM
    const resetBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Reset filters')
    ) as HTMLButtonElement;
    assert.ok(resetBtn, 'Reset filters button must be rendered when filtered');

    act(() => {
      resetBtn.click();
    });

    // Wait for reset and assert resulting query parameters have no prompt_id/status
    // and offset is 0
    await waitFor(() => {
      const lastOpt = capturedOptions[capturedOptions.length - 1];
      assert.equal(lastOpt.prompt_id, undefined);
      assert.equal(lastOpt.status, undefined);
      assert.equal(lastOpt.offset, 0);
      assert.equal(lastOpt.limit, 25);
    });

    // Verify observable DOM updates: select reset to empty and reset button removed
    assert.equal(promptSelect.value, '');
    const resetBtnAfter = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Reset filters')
    );
    assert.equal(resetBtnAfter, undefined, 'Reset button must be removed after reset');
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        api.getLLMCalls = originalGetLLMCalls;
      } finally {
        await teardownDOM();
      }
    }
  }
});

test(
  'DOM interaction: clicking Inspect opens detail modal, and close button dismisses it',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['llmCalls', { limit: 25, offset: 0 }], [SAMPLE_CALL]);

  try {
    const { container, unmount } = mountInspector(queryClient);
    unmountComponent = unmount;

    // 1. Initial state: modal is not rendered in DOM
    let closeBtn = container.querySelector('button[aria-label="Close modal"]');
    assert.equal(closeBtn, null, 'Modal close button should not exist initially');

    // 2. Click Inspect button on the table row
    const inspectBtn = container.querySelector('tbody tr button') as HTMLButtonElement;
    assert.ok(inspectBtn, 'Inspect button must exist in table row');

    act(() => {
      inspectBtn.click();
    });

    // 3. Verify modal opened with the selected record's actual fields
    closeBtn = container.querySelector('button[aria-label="Close modal"]');
    assert.ok(closeBtn, 'Modal close button must now exist in DOM');
    assert.match(container.textContent || '', /call-sample-001/);
    assert.match(container.textContent || '', /extract_claims/);
    assert.match(container.textContent || '', /Cache Hit/);
    assert.match(
      container.textContent || '',
      /Extract entity claims from message text/
    );

    // 4. Click the modal close button
    act(() => {
      (closeBtn as HTMLButtonElement).click();
    });

    // 5. Verify modal is dismissed and removed from DOM
    closeBtn = container.querySelector('button[aria-label="Close modal"]');
    assert.equal(closeBtn, null, 'Modal should be dismissed from DOM');
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownDOM();
    }
  }
});
