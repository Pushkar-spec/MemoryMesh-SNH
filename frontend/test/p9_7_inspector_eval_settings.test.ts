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

// ---------------------------------------------------------------------------
// Unit & Integration Tests for P9.7 Step 3: Evaluation Dashboard
// ---------------------------------------------------------------------------

const { EvaluationPage } = await import('../src/pages/EvaluationPage.tsx');
const { SafeMarkdownViewer } = await import(
  '../src/components/evaluation/SafeMarkdownViewer.tsx'
);

const SAMPLE_EVAL_SUMMARY = {
  run_id: 'run-eval-20261116',
  created_at: '2026-11-16T04:31:32Z',
  mode: 'all',
  systems: [
    'B0 (naive RAG)',
    'MM (structured)',
    'MM (engine-only)',
    'MM (e2e)',
  ],
  metrics: {
    current_accuracy: {
      'B0 (naive RAG)': 0.5849056,
      'MM (structured)': 1.0,
      'MM (engine-only)': 1.0,
      'MM (e2e)': 0.849056,
    },
    as_of_accuracy: {
      'B0 (naive RAG)': 0.363636,
      'MM (structured)': 1.0,
      'MM (engine-only)': 1.0,
      'MM (e2e)': 0.90909,
    },
    history_accuracy: {
      'B0 (naive RAG)': 0.181818,
      'MM (structured)': 1.0,
      'MM (engine-only)': 1.0,
      'MM (e2e)': 1.0,
    },
    stale_answer_rate: {
      'B0 (naive RAG)': 0.346938,
      'MM (structured)': 0.0,
      'MM (engine-only)': 0.0,
      'MM (e2e)': 0.02,
    },
    conflict_recall: {
      'B0 (naive RAG)': 0.8,
      'MM (structured)': 1.0,
      'MM (engine-only)': 1.0,
      'MM (e2e)': 1.0,
    },
    conflict_false_alarm_rate: {
      'B0 (naive RAG)': 0.613861,
      'MM (structured)': 0.0,
      'MM (engine-only)': 0.0,
      'MM (e2e)': 0.0,
    },
    impact_recall: {
      'B0 (naive RAG)': null,
      'MM (structured)': 1.0,
      'MM (engine-only)': 1.0,
      'MM (e2e)': 1.0,
    },
    impact_precision: {
      'B0 (naive RAG)': null,
      'MM (structured)': 1.0,
      'MM (engine-only)': 1.0,
      'MM (e2e)': 1.0,
    },
    provenance_correctness: {
      'B0 (naive RAG)': null,
      'MM (structured)': 1.0,
      'MM (engine-only)': 1.0,
      'MM (e2e)': 0.9375,
    },
    abstention_accuracy: {
      'B0 (naive RAG)': 0.2,
      'MM (structured)': 1.0,
      'MM (engine-only)': 1.0,
      'MM (e2e)': 0.8,
    },
    engine_decision_accuracy: {
      'B0 (naive RAG)': null,
      'MM (structured)': 1.0,
      'MM (engine-only)': 1.0,
      'MM (e2e)': 1.0,
    },
    avg_llm_calls_per_question: {
      'B0 (naive RAG)': 1.0,
      'MM (structured)': 0.0,
      'MM (engine-only)': 0.0,
      'MM (e2e)': 1.68468,
    },
    avg_latency_per_question: {
      'B0 (naive RAG)': 0.008022,
      'MM (structured)': 0.000991,
      'MM (engine-only)': 0.000468,
      'MM (e2e)': 0.004361,
    },
  },
  scenarios: 51,
  questions: 111,
};

const SAMPLE_MARKDOWN_REPORT = `# MemoryMesh Evaluation Report & G2 Gate Verification

**Execution Timestamp:** \`20261116_043132\`
**Total Scenarios Evaluated:** 51
**Total Questions Evaluated:** 111
**G2 Gate Status:** **\`PASS\`**

---

## A. Executive Summary

Resolving memory at write time achieves **100.0% Current Accuracy** and **0.0% Stale Answer Rate**.

### Mode Execution Statuses
| Mode | Required Role | Status | Description |
| :--- | :--- | :---: | :--- |
| \`structured\` | Canonical G2 Mode | **\`COMPLETED\`** | Canonical mode |
| \`engine-only\` | Canonical G2 Mode | **\`COMPLETED\`** | Canonical mode |
| \`e2e\` | Canonical G2 Mode | **\`COMPLETED\`** | Deterministic simulation |
| \`baseline\` | Canonical G2 Mode | **\`COMPLETED\`** | Canonical mode |

- Core metric 1: Deterministic resolution
- Core metric 2: Auditable provenance graph
`;

function mountEvaluation(queryClient: QueryClient) {
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  act(() => {
    root.render(
      React.createElement(
        QueryClientProvider,
        { client: queryClient },
        React.createElement(EvaluationPage)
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

test('evaluation: SafeMarkdownViewer renders headings, lists, tables, and bold text safely', () => {
  const html = renderToStaticMarkup(
    React.createElement(SafeMarkdownViewer, { content: SAMPLE_MARKDOWN_REPORT })
  );

  // 1. Headings (h1, h2, h3)
  assert.match(html, /<h1[^>]*>[\s\S]*?MemoryMesh Evaluation Report/);
  assert.match(html, /<h2[^>]*>[\s\S]*?A\. Executive Summary/);
  assert.match(html, /<h3[^>]*>[\s\S]*?Mode Execution Statuses/);

  // 2. Bold and inline code elements
  assert.match(html, /<strong[^>]*>100\.0% Current Accuracy<\/strong>/);
  assert.match(html, /<code[^>]*>20261116_043132<\/code>/);

  // 3. Table rendering with thead, tbody, th, td
  assert.match(html, /<table[^>]*>/);
  assert.match(html, /<th[^>]*>[\s\S]*?Required Role<\/th>/);
  assert.match(html, /<td[^>]*>[\s\S]*?Canonical G2 Mode<\/td>/);
  assert.match(html, /<td[^>]*>[\s\S]*?COMPLETED[\s\S]*?<\/td>/);

  // 4. List elements
  assert.match(html, /<ul[^>]*>/);
  assert.match(html, /<li[^>]*>[\s\S]*?Deterministic resolution<\/li>/);

  // 5. Horizontal rule
  assert.match(html, /<hr[^>]*>/);
});

test(
  'evaluation: EvaluationPage renders all 4 distinct systems and overview metadata',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['evalSummary'], SAMPLE_EVAL_SUMMARY);
  queryClient.setQueryData(['evalReport'], SAMPLE_MARKDOWN_REPORT);

  try {
    const { container, unmount } = mountEvaluation(queryClient);
    unmountComponent = unmount;

    // 1. Overview metadata cards
    assert.match(container.textContent || '', /run-eval-20261116/);
    assert.match(container.textContent || '', /51/);
    assert.match(container.textContent || '', /111/);
    assert.match(container.textContent || '', /all/);

    // 2. Table headers for all 4 distinct systems
    assert.match(container.textContent || '', /B0 \(naive RAG\)/);
    assert.match(container.textContent || '', /MM \(structured\)/);
    assert.match(container.textContent || '', /MM \(engine-only\)/);
    assert.match(container.textContent || '', /MM \(e2e\)/);

    // 3. System badges
    assert.match(container.textContent || '', /Baseline/);
    assert.match(container.textContent || '', /Canonical G2/);
    assert.match(container.textContent || '', /Deterministic/);
    assert.match(container.textContent || '', /Full System/);

    // 4. Metrics values
    assert.match(container.textContent || '', /Current Accuracy/);
    assert.match(container.textContent || '', /58\.5%/);
    assert.match(container.textContent || '', /100\.0%/);
    assert.match(container.textContent || '', /84\.9%/);
    assert.match(container.textContent || '', /Stale Answer Rate/);
    assert.match(container.textContent || '', /34\.7%/);

    // 5. Report markdown section
    assert.match(container.textContent || '', /A\. Executive Summary/);
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownDOM();
    }
  }
});

test(
  'evaluation: EvaluationPage handles null metrics as n/a without converting to zero',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['evalSummary'], SAMPLE_EVAL_SUMMARY);
  queryClient.setQueryData(['evalReport'], SAMPLE_MARKDOWN_REPORT);

  try {
    const { container, unmount } = mountEvaluation(queryClient);
    unmountComponent = unmount;

    // B0 has null for impact_recall, impact_precision, provenance_correctness
    const naSpans = Array.from(container.querySelectorAll('span')).filter(
      (el) => el.textContent === 'n/a'
    );
    assert.ok(
      naSpans.length >= 4,
      `Expected at least 4 n/a metric cells for B0, found ${naSpans.length}`
    );

    // Table rows
    const rows = Array.from(container.querySelectorAll('tbody tr'));
    const impactRow = rows.find((r) => r.textContent?.includes('Impact Recall'));
    assert.ok(impactRow, 'Impact Recall row must exist in table');

    // B0 column in Impact Recall row must be 'n/a', not '0%' or '0.0%'
    const cells = Array.from(impactRow.querySelectorAll('td'));
    assert.equal(cells[1].textContent?.trim(), 'n/a');
    assert.notEqual(cells[1].textContent?.trim(), '0.0%');
    assert.notEqual(cells[1].textContent?.trim(), '0%');
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownDOM();
    }
  }
});

test(
  'evaluation: EvaluationPage renders loading, empty, and error states for summary',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  // 1. Loading state
  const loadingClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  // Query with no data and pending promise simulates loading
  loadingClient.prefetchQuery({
    queryKey: ['evalSummary'],
    queryFn: () => new Promise(() => {}),
  });

  try {
    const { container, unmount } = mountEvaluation(loadingClient);
    unmountComponent = unmount;
    assert.ok(container.querySelector('.animate-spin'), 'Loading spinner must be rendered');
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownDOM();
    }
  }

  // 2. Empty state: summary returns null -> 'No evaluation results found'
  const emptyClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  emptyClient.setQueryData(['evalSummary'], null);
  const { teardownDOM: teardownEmpty } = setupDOM();
  try {
    const { container, unmount } = mountEvaluation(emptyClient);
    unmountComponent = unmount;
    assert.match(container.textContent || '', /No evaluation results found/);
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownEmpty();
    }
  }

  // 3. Missing/empty systems metadata -> explicit 'No evaluation systems found' state
  const missingSystemsClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  missingSystemsClient.setQueryData(['evalSummary'], {
    ...SAMPLE_EVAL_SUMMARY,
    systems: [],
  });
  const { teardownDOM: teardownMissing } = setupDOM();
  try {
    const { container, unmount } = mountEvaluation(missingSystemsClient);
    unmountComponent = unmount;
    assert.match(container.textContent || '', /No evaluation systems found/);
    assert.match(
      container.textContent || '',
      /Evaluation results do not contain system comparison metadata/
    );
    // Must NOT render invented columns or fallback table headers
    assert.doesNotMatch(container.textContent || '', /B0 \(naive RAG\)/);
    assert.doesNotMatch(container.textContent || '', /MM \(structured\)/);
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownMissing();
    }
  }

  // 4. Undefined systems property -> explicit 'No evaluation systems found' state
  const undefinedSystemsClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const summaryWithoutSystems = { ...SAMPLE_EVAL_SUMMARY };
  delete (summaryWithoutSystems as Record<string, unknown>).systems;
  undefinedSystemsClient.setQueryData(['evalSummary'], summaryWithoutSystems);
  const { teardownDOM: teardownUndef } = setupDOM();
  try {
    const { container, unmount } = mountEvaluation(undefinedSystemsClient);
    unmountComponent = unmount;
    assert.match(container.textContent || '', /No evaluation systems found/);
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownUndef();
    }
  }

  // 5. Error state
  const errorClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const origGetSummary = api.getEvalSummary;
  api.getEvalSummary = async () => {
    throw new Error('Backend connection refused');
  };
  const { teardownDOM: teardownErr } = setupDOM();
  try {
    const { container, unmount } = mountEvaluation(errorClient);
    unmountComponent = unmount;
    await waitFor(() => {
      assert.match(
        container.textContent || '',
        /Failed to load evaluation benchmark results/
      );
    });
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        api.getEvalSummary = origGetSummary;
      } finally {
        await teardownErr();
      }
    }
  }
});

test(
  'evaluation: EvaluationPage handles report query failure independently without hiding metrics',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const origGetReport = api.getEvalReport;
  api.getEvalReport = async () => {
    throw new Error('Report artifact missing on server');
  };

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['evalSummary'], SAMPLE_EVAL_SUMMARY);

  try {
    const { container, unmount } = mountEvaluation(queryClient);
    unmountComponent = unmount;

    // 1. Metrics table and overview cards MUST remain visible and populated
    assert.match(container.textContent || '', /run-eval-20261116/);
    assert.match(container.textContent || '', /Current Accuracy/);
    assert.match(container.textContent || '', /58\.5%/);
    assert.match(container.textContent || '', /100\.0%/);

    // 2. Report section renders an isolated error callout with retry action
    await waitFor(() => {
      assert.match(
        container.textContent || '',
        /Failed to load evaluation Markdown report/
      );
      assert.match(
        container.textContent || '',
        /Report artifact missing on server/
      );
    });

    const retryBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Retry Report')
    );
    assert.ok(retryBtn, 'Retry Report button must be rendered in report section');
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        api.getEvalReport = origGetReport;
      } finally {
        await teardownDOM();
      }
    }
  }
});

test(
  'DOM interaction: EvaluationPage refresh action triggers refetch for both queries',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  let summaryFetchCount = 0;
  let reportFetchCount = 0;

  const origGetSummary = api.getEvalSummary;
  const origGetReport = api.getEvalReport;

  api.getEvalSummary = async () => {
    summaryFetchCount++;
    return SAMPLE_EVAL_SUMMARY;
  };

  api.getEvalReport = async () => {
    reportFetchCount++;
    return SAMPLE_MARKDOWN_REPORT;
  };

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 0 } },
  });
  queryClient.setQueryData(['evalSummary'], SAMPLE_EVAL_SUMMARY);
  queryClient.setQueryData(['evalReport'], SAMPLE_MARKDOWN_REPORT);

  try {
    const { container, unmount } = mountEvaluation(queryClient);
    unmountComponent = unmount;

    // Initial counts
    assert.equal(summaryFetchCount, 0);
    assert.equal(reportFetchCount, 0);

    // 1. Click header Refresh button
    const refreshBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Refresh')
    ) as HTMLButtonElement;
    assert.ok(refreshBtn, 'Header Refresh button must exist in DOM');

    act(() => {
      refreshBtn.click();
    });

    // Wait for both queries to refetch
    await waitFor(() => {
      assert.ok(summaryFetchCount >= 1, 'Expected api.getEvalSummary call');
      assert.ok(reportFetchCount >= 1, 'Expected api.getEvalReport call');
    });

    // 2. Click report section Reload report button
    const reloadReportBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Reload report')
    ) as HTMLButtonElement;
    assert.ok(reloadReportBtn, 'Reload report button must exist in report section');

    const prevReportCount = reportFetchCount;
    act(() => {
      reloadReportBtn.click();
    });

    await waitFor(() => {
      assert.ok(reportFetchCount > prevReportCount, 'Expected report reload call');
    });
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        api.getEvalSummary = origGetSummary;
        api.getEvalReport = origGetReport;
      } finally {
        await teardownDOM();
      }
    }
  }
});

test(
  'evaluation: SafeMarkdownViewer renders blockquotes, table alignment, and escaped pipes',
  () => {
  const content = `# Title

> **Write-time memory resolution is superior**

| Metric | Required Role | Status |
| :--- | :---: | ---: |
| 'make eval' \\| partial | Canonical G2 Mode | **\`COMPLETED\`** |

- Root item
  - Indented child
`;

  const html = renderToStaticMarkup(
    React.createElement(SafeMarkdownViewer, { content })
  );

  // 1. Blockquote
  assert.match(html, /<blockquote[^>]*>[\s\S]*?Write-time memory resolution/);

  // 2. Table alignment classes
  assert.match(html, /<th[^>]*class="[^"]*text-left[^"]*"[^>]*>Metric<\/th>/);
  assert.match(html, /<th[^>]*class="[^"]*text-center[^"]*"[^>]*>Required Role<\/th>/);
  assert.match(html, /<th[^>]*class="[^"]*text-right[^"]*"[^>]*>Status<\/th>/);

  // 3. Escaped pipe inside cell '|' preserved without creating extra column
  assert.match(html, /make eval.*\|.*partial/);

  // 4. Nested list margin style
  assert.match(html, /style="margin-left:\s*1\.25rem"/);
});

test(
  'evaluation: SafeMarkdownViewer neutralizes raw HTML and blocks unsafe link schemes',
  () => {
  const content = `
<script>alert("xss")</script>
<img src="x" onerror="alert(1)" />
[Safe Link](https://memorymesh.dev/docs)
[Safe Mailto](mailto:support@memorymesh.dev)
[Safe Root](/docs/eval)
[Safe Fragment](#section-h)
[Protocol Relative](//example.com/exploit)
[UNC Path](\\\\attacker.com\\share)
[Backslash Path](/docs\\page)
[Malicious Script](javascript:alert('pwned'))
[Obfuscated JS](java\tscript:alert('pwned'))
[Encoded JS](%6a%61%76%61%73%63%72%69%70%74%3aalert(1))
[Encoded Colon](javascript%3aalert(1))
[Encoded Tab](java%09script:alert(1))
[Data Payload](data:text/html,<script>alert(1)</script>)
[VBScript](vbscript:msgbox('alert'))
[File URL](file:///etc/passwd)
[Blob URL](blob:https://example.com/uuid)
`;

  const html = renderToStaticMarkup(
    React.createElement(SafeMarkdownViewer, { content })
  );

  // 1. Raw HTML tags are not created as HTML elements; must be escaped plain text
  assert.doesNotMatch(html, /<script>/);
  assert.doesNotMatch(html, /<img\s/);
  assert.match(html, /&lt;script&gt;alert\(&quot;xss&quot;\)&lt;\/script&gt;/);

  // 2. Safe links create anchor tags with target="_blank"
  assert.match(
    html,
    new RegExp(
      '<a href="https://memorymesh\\.dev/docs" ' +
      'target="_blank" rel="noopener noreferrer"[^>]*>Safe Link</a>'
    )
  );
  assert.match(
    html,
    new RegExp(
      '<a href="mailto:support@memorymesh\\.dev" ' +
      'target="_blank" rel="noopener noreferrer"[^>]*>Safe Mailto</a>'
    )
  );
  assert.match(
    html,
    new RegExp(
      '<a href="/docs/eval" ' +
      'target="_blank" rel="noopener noreferrer"[^>]*>Safe Root</a>'
    )
  );
  assert.match(
    html,
    new RegExp(
      '<a href="#section-h" ' +
      'target="_blank" rel="noopener noreferrer"[^>]*>Safe Fragment</a>'
    )
  );

  // 3. Protocol-relative, UNC, and backslash paths are blocked as inert text
  assert.doesNotMatch(html, /<a href="\/\//);
  assert.doesNotMatch(html, /<a href="[^"]*\\\\/);
  assert.match(html, /\[Protocol Relative\]\(\/\/example\.com\/exploit\)/);
  assert.match(html, /\[UNC Path\]/);
  assert.match(html, /\[Backslash Path\]/);

  // 4. Dangerous, obfuscated, and percent-encoded schemes are neutralized as inert plain text
  assert.doesNotMatch(html, /<a href="javascript:/i);
  assert.doesNotMatch(html, /<a href="data:/i);
  assert.doesNotMatch(html, /<a href="vbscript:/i);
  assert.doesNotMatch(html, /<a href="file:/i);
  assert.doesNotMatch(html, /<a href="blob:/i);
  assert.doesNotMatch(html, /<a href="[^"]*%6a%61/i);
  assert.doesNotMatch(html, /<a href="[^"]*javascript%3a/i);
  assert.doesNotMatch(html, /<a href="[^"]*java%09/i);
  assert.match(html, /\[Malicious Script\]\(javascript:alert/);
  assert.match(html, /\[Obfuscated JS\]/);
  assert.match(html, /\[Encoded JS\]\(%6a%61%76%61%73%63%72%69%70%74%3aalert\(1\)\)/);
  assert.match(html, /\[Encoded Colon\]\(javascript%3aalert\(1\)\)/);
  assert.match(html, /\[Encoded Tab\]\(java%09script:alert\(1\)\)/);
  assert.match(html, /\[Data Payload\]\(data:text\/html/);
  assert.match(html, /\[VBScript\]\(vbscript:msgbox/);
  assert.match(html, /\[File URL\]\(file:\/\/\/etc\/passwd\)/);
  assert.match(html, /\[Blob URL\]\(blob:https:\/\/example\.com\/uuid\)/);
});

test(
  'DOM interaction: SafeMarkdownViewer code block copy button invokes clipboard API',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  let copiedText = '';
  const originalClipboard = navigator.clipboard;
  // Mock navigator.clipboard
  Object.defineProperty(navigator, 'clipboard', {
    value: {
      writeText: async (text: string) => {
        copiedText = text;
      },
    },
    configurable: true,
    writable: true,
  });

  try {
    const container = document.createElement('div');
    document.body.appendChild(container);
    const root = createRoot(container);
    unmountComponent = () => {
      act(() => {
        root.unmount();
      });
      container.remove();
    };

    act(() => {
      root.render(
        React.createElement(SafeMarkdownViewer, {
          content: '```json\n{"status": "ok"}\n```',
        })
      );
    });

    const copyBtn = container.querySelector(
      'button[aria-label="Copy code block"]'
    ) as HTMLButtonElement;
    assert.ok(copyBtn, 'Copy button must be rendered in code block');

    await act(async () => {
      copyBtn.click();
    });

    assert.equal(copiedText, '{"status": "ok"}');
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        Object.defineProperty(navigator, 'clipboard', {
          value: originalClipboard,
          configurable: true,
          writable: true,
        });
      } finally {
        await teardownDOM();
      }
    }
  }
});

test(
  'DOM interaction: EvaluationPage Retry Report button triggers report query refetch',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  let reportFetchCount = 0;
  const origGetReport = api.getEvalReport;

  api.getEvalReport = async () => {
    reportFetchCount++;
    if (reportFetchCount === 1) {
      throw new Error('Transient server error');
    }
    return SAMPLE_MARKDOWN_REPORT;
  };

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['evalSummary'], SAMPLE_EVAL_SUMMARY);

  try {
    const { container, unmount } = mountEvaluation(queryClient);
    unmountComponent = unmount;

    // 1. Initial report fetch fails -> error banner with Retry Report button
    await waitFor(() => {
      assert.match(
        container.textContent || '',
        /Failed to load evaluation Markdown report/
      );
    });

    const retryBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Retry Report')
    ) as HTMLButtonElement;
    assert.ok(retryBtn, 'Retry Report button must be rendered on report error');

    // 2. Click Retry Report
    act(() => {
      retryBtn.click();
    });

    // 3. Second report query succeeds -> report markdown rendered
    await waitFor(() => {
      assert.ok(reportFetchCount >= 2, 'Expected at least 2 getEvalReport calls');
      assert.match(
        container.textContent || '',
        /MemoryMesh Evaluation Report & G2 Gate Verification/
      );
    });
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        api.getEvalReport = origGetReport;
      } finally {
        await teardownDOM();
      }
    }
  }
});

test(
  'evaluation: EvaluationPage preserves report display when summary query fails',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const origGetSummary = api.getEvalSummary;
  const origGetReport = api.getEvalReport;

  api.getEvalSummary = async () => {
    throw new Error('Database connection failed');
  };
  api.getEvalReport = async () => {
    return SAMPLE_MARKDOWN_REPORT;
  };

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['evalReport'], SAMPLE_MARKDOWN_REPORT);

  try {
    const { container, unmount } = mountEvaluation(queryClient);
    unmountComponent = unmount;

    // 1. Summary section displays its isolated ErrorState
    await waitFor(() => {
      assert.match(
        container.textContent || '',
        /Failed to load evaluation benchmark results/
      );
    });

    // 2. Report section is rendered independently and successfully
    assert.match(
      container.textContent || '',
      /MemoryMesh Evaluation Report & G2 Gate Verification/
    );
    assert.match(
      container.textContent || '',
      /Resolving memory at write time achieves/
    );
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        api.getEvalSummary = origGetSummary;
        api.getEvalReport = origGetReport;
      } finally {
        await teardownDOM();
      }
    }
  }
});


// ---------------------------------------------------------------------------
// Unit & Integration Tests for P9.7 Step 4: Settings Page
// ---------------------------------------------------------------------------

const { SettingsPage } = await import('../src/pages/SettingsPage.tsx');

const SAMPLE_CATALOG = {
  sources: [
    {
      id: 'sysadmin_priya',
      name: 'Priya (Sysadmin)',
      type: 'admin' as const,
      reliability: 0.9,
      notes: 'Primary infrastructure maintainer',
    },
    {
      id: 'intern_chat',
      name: 'Intern (Chat)',
      type: 'chat' as const,
      reliability: 0.3,
      notes: '',
    },
  ],
  attributes: [
    {
      attribute: 'python_version',
      description: 'Python runtime version on a server',
      cardinality: 'single' as const,
      value_type: 'version' as const,
      half_life_days: null,
      allowed_values: [],
      aliases: ['python', 'runtime'],
    },
    {
      attribute: 'service_status',
      description: 'Operational status',
      cardinality: 'single' as const,
      value_type: 'enum' as const,
      half_life_days: 14,
      allowed_values: ['up', 'down', 'degraded', 'maintenance'],
      aliases: ['status'],
    },
    {
      attribute: 'runs_service',
      description: 'Services hosted on a server',
      cardinality: 'multi' as const,
      value_type: 'text' as const,
      half_life_days: null,
      allowed_values: [],
      aliases: [],
    },
  ],
  entities: [
    {
      name: 'Server A',
      type: 'server',
      aliases: ['srv-a', 'server-a', 'the main API box'],
    },
    {
      name: 'Library X',
      type: 'library',
      aliases: [],
    },
  ],
  thresholds: {
    min_extract_confidence: 0.4,
    replace_margin: 0.8,
    reject_ratio: 0.5,
    revert_margin: 1.0,
    max_confidence: 0.99,
    review_penalty: 0.5,
    stale_floor: 0.3,
    dispute_autoresolve_ratio: 0.5,
  },
  ablation: {
    use_temporal: true,
    use_trust: true,
    use_cardinality: true,
    use_context: false,
    use_propagation: true,
  },
};

function mountSettings(queryClient: QueryClient) {
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  act(() => {
    root.render(
      React.createElement(
        QueryClientProvider,
        { client: queryClient },
        React.createElement(SettingsPage)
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

test(
  'settings: SettingsPage renders all configuration sections and human-readable labels',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['catalog'], SAMPLE_CATALOG);

  try {
    const { container, unmount } = mountSettings(queryClient);
    unmountComponent = unmount;
    const text = container.textContent || '';

    // 1. Page header & read-only indicator
    assert.match(text, /System Settings/);
    assert.match(text, /Read-only/);

    // 2. Section titles
    assert.match(text, /Engine Thresholds/);
    assert.match(text, /Ablation Flags/);
    assert.match(text, /Source Reliabilities/);
    assert.match(text, /Attribute Catalog/);
    assert.match(text, /Curated Entity Aliases/);

    // 3. Threshold labels and formatted numbers
    assert.match(text, /Min Extract Confidence/);
    assert.match(text, /0\.40/);
    assert.match(text, /Replace Margin/);
    assert.match(text, /0\.80/);
    assert.match(text, /Max Confidence/);
    assert.match(text, /0\.99/);

    // 4. Ablation flags & boolean states
    assert.match(text, /Temporal Validity Windows/);
    assert.match(text, /Context Scope Isolation/);
    assert.match(text, /Enabled/);
    assert.match(text, /Disabled/);

    // 5. Sources & reliability scores
    assert.match(text, /Priya \(Sysadmin\)/);
    assert.match(text, /sysadmin_priya/);
    assert.match(text, /90\.0%/);
    assert.match(text, /Primary infrastructure maintainer/);
    assert.match(text, /Intern \(Chat\)/);
    assert.match(text, /30\.0%/);

    // 6. Attributes, half-life, cardinality, allowed values, aliases
    assert.match(text, /python_version/);
    assert.match(text, /service_status/);
    assert.match(text, /14 days/);
    assert.match(text, /degraded/);
    assert.match(text, /runs_service/);
    assert.match(text, /multi/);

    // 7. Curated entity aliases
    assert.match(text, /Server A/);
    assert.match(text, /srv-a/);
    assert.match(text, /the main API box/);
    assert.match(text, /Library X/);

    // 8. Strictly read-only: no editable form inputs
    assert.equal(container.querySelectorAll('input').length, 0);
    assert.equal(container.querySelectorAll('textarea').length, 0);
    assert.equal(container.querySelectorAll('select').length, 0);
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownDOM();
    }
  }
});

test(
  'settings: distinguishes zero values from unset/null values across schema types',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['catalog'], {
    sources: [
      {
        id: 'untrusted_bot',
        name: 'Untrusted Bot',
        type: 'agent' as const,
        reliability: 0,
        notes: '',
      },
    ],
    attributes: [
      {
        attribute: 'zero_ttl_attr',
        description: 'Zero half-life vs unset check',
        cardinality: 'single' as const,
        value_type: 'text' as const,
        half_life_days: 0,
        allowed_values: [],
        aliases: [],
      },
      {
        attribute: 'unset_ttl_attr',
        description: 'Null half-life check',
        cardinality: 'single' as const,
        value_type: 'text' as const,
        half_life_days: null,
        allowed_values: [],
        aliases: [],
      },
    ],
    entities: [
      {
        name: 'Orphan Box',
        type: 'server',
        aliases: [],
      },
    ],
    thresholds: {
      min_extract_confidence: 0,
      reject_ratio: null,
      stale_floor: undefined,
      custom_precision_threshold: 0.875,
    },
    ablation: {
      use_temporal: true,
      use_trust: false,
      experimental_flag: null,
    },
  });

  try {
    const { container, unmount } = mountSettings(queryClient);
    unmountComponent = unmount;
    const text = container.textContent || '';

    // Zero numeric threshold preserved as 0.00 (not treated as Unset)
    assert.match(text, /Min Extract Confidence/);
    assert.match(text, /0\.00/);
    assert.match(text, /0\.875/);

    // Null / undefined threshold and ablation fields explicitly marked Unset
    assert.match(text, /Reject Ratio/);
    assert.match(text, /Stale Floor/);
    assert.match(text, /Experimental Flag/);
    assert.match(text, /Unset/);

    // Zero source reliability renders as 0.0%
    assert.match(text, /0\.0%/);

    // Attribute half-life: 0 days vs No decay (unset)
    assert.match(text, /0 days/);
    assert.match(text, /No decay \(unset\)/);

    // Empty notes and aliases handled explicitly
    assert.match(text, /No notes/);
    assert.match(text, /No aliases/);
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownDOM();
    }
  }
});

test(
  'settings: filters out sensitive keys and never exposes secrets in the DOM',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['catalog'], {
    ...SAMPLE_CATALOG,
    thresholds: {
      ...SAMPLE_CATALOG.thresholds,
      api_key: 'sk-live-secret-999',
      ANTHROPIC_API_KEY: 'sk-ant-secret-123',
      auth_token: 'bearer-tok-xyz',
      client_secret: 'super-secret-value',
      db_password: 'pg-password-999',
      private_key: '-----BEGIN PRIVATE KEY-----',
    },
    ablation: {
      ...SAMPLE_CATALOG.ablation,
      credentials: 'admin:secretpass',
      internal_auth: true,
    },
    entities: [
      {
        name: 'Server A',
        type: 'server',
        aliases: ['srv-a'],
        api_key: 'entity-secret-key',
        secret_token: 'entity-secret-tok',
      },
    ],
  });

  try {
    const { container, unmount } = mountSettings(queryClient);
    unmountComponent = unmount;
    const html = container.innerHTML;
    const text = container.textContent || '';

    // Safe canonical values still render
    assert.match(text, /Min Extract Confidence/);
    assert.match(text, /Server A/);

    // Sensitive keys and secret values MUST NEVER appear in HTML or text
    const forbiddenStrings = [
      'sk-live-secret-999',
      'sk-ant-secret-123',
      'bearer-tok-xyz',
      'super-secret-value',
      'pg-password-999',
      'BEGIN PRIVATE KEY',
      'admin:secretpass',
      'entity-secret-key',
      'entity-secret-tok',
      'ANTHROPIC_API_KEY',
      'client_secret',
      'db_password',
      'auth_token',
    ];
    for (const secret of forbiddenStrings) {
      assert.doesNotMatch(
        html,
        new RegExp(secret),
        `Sensitive string "${secret}" must not appear in Settings DOM`
      );
    }
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownDOM();
    }
  }
});

test(
  'settings: handles partially empty sections without hiding populated configuration',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(['catalog'], {
    sources: SAMPLE_CATALOG.sources,
    attributes: [],
    entities: [],
    thresholds: {},
    ablation: {},
  });

  try {
    const { container, unmount } = mountSettings(queryClient);
    unmountComponent = unmount;
    const text = container.textContent || '';

    // Populated section still renders
    assert.match(text, /Priya \(Sysadmin\)/);

    // Empty sub-sections display clear notices
    assert.match(text, /No engine thresholds reported/);
    assert.match(text, /No ablation flags reported/);
    assert.match(text, /No attribute definitions configured/);
    assert.match(text, /No curated entity aliases configured/);
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownDOM();
    }
  }
});

test(
  'settings: SettingsPage renders loading, empty, and error states with retry interaction',
  async () => {
  // 1. Loading state
  const { teardownDOM: teardownLoading } = setupDOM();
  let unmountComponent = () => {};
  const loadingClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  loadingClient.prefetchQuery({
    queryKey: ['catalog'],
    queryFn: () => new Promise(() => {}),
  });

  try {
    const { container, unmount } = mountSettings(loadingClient);
    unmountComponent = unmount;
    assert.ok(
      container.querySelector('.animate-spin'),
      'Loading spinner must be rendered while fetching catalog'
    );
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownLoading();
    }
  }

  // 2. Empty state when catalog is empty
  const { teardownDOM: teardownEmpty } = setupDOM();
  const emptyClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  emptyClient.setQueryData(['catalog'], {
    sources: [],
    attributes: [],
    entities: [],
    thresholds: {},
    ablation: {},
  });

  try {
    const { container, unmount } = mountSettings(emptyClient);
    unmountComponent = unmount;
    assert.match(
      container.textContent || '',
      /No configuration catalog available/
    );
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownEmpty();
    }
  }

  // 3. Unavailable state when catalog is null
  const { teardownDOM: teardownNull } = setupDOM();
  const nullClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  nullClient.setQueryData(['catalog'], null);

  try {
    const { container, unmount } = mountSettings(nullClient);
    unmountComponent = unmount;
    assert.match(
      container.textContent || '',
      /No configuration catalog available/
    );
  } finally {
    try {
      unmountComponent();
    } finally {
      await teardownNull();
    }
  }

  // 4. Error state and Retry button interaction
  const { teardownDOM: teardownErr } = setupDOM();
  const origGetCatalog = api.getCatalog;
  let fetchCount = 0;

  api.getCatalog = async () => {
    fetchCount++;
    if (fetchCount === 1) {
      throw new Error('Catalog service unavailable');
    }
    return SAMPLE_CATALOG;
  };

  const errorClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });

  try {
    const { container, unmount } = mountSettings(errorClient);
    unmountComponent = unmount;

    await waitFor(() => {
      assert.match(
        container.textContent || '',
        /Failed to load system settings/
      );
      assert.match(
        container.textContent || '',
        /Catalog service unavailable/
      );
    });

    const retryBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Retry')
    ) as HTMLButtonElement;
    assert.ok(retryBtn, 'Retry button must be rendered on catalog error');

    act(() => {
      retryBtn.click();
    });

    await waitFor(() => {
      assert.ok(fetchCount >= 2, 'Retry button must refetch api.getCatalog');
      assert.match(container.textContent || '', /Min Extract Confidence/);
      assert.match(container.textContent || '', /Priya \(Sysadmin\)/);
    });
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        api.getCatalog = origGetCatalog;
      } finally {
        await teardownErr();
      }
    }
  }
});

test(
  'DOM interaction: SettingsPage Refresh button triggers catalog refetch',
  async () => {
  const { teardownDOM } = setupDOM();
  let unmountComponent = () => {};

  let catalogFetchCount = 0;
  const origGetCatalog = api.getCatalog;
  api.getCatalog = async () => {
    catalogFetchCount++;
    return SAMPLE_CATALOG;
  };

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 0 } },
  });
  queryClient.setQueryData(['catalog'], SAMPLE_CATALOG);

  try {
    const { container, unmount } = mountSettings(queryClient);
    unmountComponent = unmount;

    assert.equal(catalogFetchCount, 0);

    const refreshBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('Refresh')
    ) as HTMLButtonElement;
    assert.ok(refreshBtn, 'Header Refresh button must exist in DOM');

    act(() => {
      refreshBtn.click();
    });

    await waitFor(() => {
      assert.ok(catalogFetchCount >= 1, 'Expected api.getCatalog refetch on click');
    });
  } finally {
    try {
      unmountComponent();
    } finally {
      try {
        api.getCatalog = origGetCatalog;
      } finally {
        await teardownDOM();
      }
    }
  }
});
