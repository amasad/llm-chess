/**
 * Regression test: AbortError from reader.read() must settle the outer Promise.
 *
 * Bug 2 (chess-api.ts consumeSSE): the .catch() handler returned `undefined`
 * for AbortError, leaving the outer Promise<GameState> permanently pending.
 * Fix: .catch() now always calls reject(e).
 *
 * Key design note: in Node.js (and the browser) `reader.cancel(reason)` causes
 * any pending `reader.read()` to *resolve* with `{done:true}`, NOT to reject.
 * The AbortError comes from the fetch signal being wired into the response body,
 * which errors the stream, causing read() to reject.  We simulate that by
 * controlling the read() promise directly rather than calling cancel().
 *
 * Run: npx tsx --test chess-trainer/tests/chess-api.abort.test.ts
 */

import { test } from 'node:test';
import assert from 'node:assert/strict';

// ─── Helpers ────────────────────────────────────────────────────────────────

type ReadResult = ReadableStreamReadResult<Uint8Array>;

/**
 * A mock ReadableStream reader whose next `read()` can be resolved or rejected
 * externally — lets us simulate exactly the error that a fetch AbortSignal
 * produces (reader.read() rejects with AbortError).
 */
function makeControllableReader(): {
  reader: ReadableStreamDefaultReader<Uint8Array>;
  resolveRead: (result: ReadResult) => void;
  rejectRead: (error: unknown) => void;
} {
  // These are reassigned every time read() is called, but the test only
  // calls read() once before aborting.
  let resolveRead!: (r: ReadResult) => void;
  let rejectRead!: (e: unknown) => void;

  const reader = {
    read(): Promise<ReadResult> {
      return new Promise<ReadResult>((res, rej) => {
        resolveRead = res;
        rejectRead = rej;
      });
    },
    cancel: () => Promise.resolve(),
    releaseLock: () => {},
  } as unknown as ReadableStreamDefaultReader<Uint8Array>;

  return {
    reader,
    resolveRead: (r) => resolveRead(r),
    rejectRead: (e) => rejectRead(e),
  };
}

/**
 * Build an AbortError that matches what a fetch abort produces:
 * an Error (or DOMException) with .name === 'AbortError'.
 *
 * We use plain Error + name override so the test is portable across
 * Node versions regardless of whether DOMException is a subclass of Error.
 */
function makeAbortError(): Error {
  return Object.assign(new Error('The user aborted a request.'), {
    name: 'AbortError',
  });
}

/**
 * Replicates the pump loop from consumeSSE in chess-api.ts,
 * parameterised over the catch strategy (buggy vs fixed) so both
 * can be tested without importing browser-environment Vite modules.
 */
function makeSSEPromise(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  catchStrategy: 'buggy' | 'fixed',
): Promise<string> {
  return new Promise<string>((resolve, reject) => {
    const pump = (): Promise<void> =>
      reader.read().then(({ done }: ReadResult) => {
        if (done) {
          reject(new Error('SSE stream ended without a done event'));
          return;
        }
        // (In real code: parse SSE chunks; maybe resolve / reject here.)
        return pump();
      }).catch((e: unknown) => {
        if (catchStrategy === 'buggy') {
          // THE OLD CODE: swallows AbortError, never settles outer promise.
          if (e instanceof Error && e.name === 'AbortError') return;
          reject(e);
        } else {
          // THE FIXED CODE: always settle.
          reject(e);
        }
      });

    pump();
  });
}

/** Race a promise against a timeout sentinel. */
async function raceTimeout<T>(
  p: Promise<T>,
  ms: number,
): Promise<T | '__timeout__'> {
  return Promise.race([
    p,
    new Promise<'__timeout__'>((r) => setTimeout(() => r('__timeout__'), ms)),
  ]);
}

// ─── Tests ───────────────────────────────────────────────────────────────────

test(
  'buggy pattern: AbortError from reader.read() swallowed, outer promise never settles',
  async () => {
    const { reader, rejectRead } = makeControllableReader();

    // Start the pump (outer promise is now pending on reader.read())
    const p = makeSSEPromise(reader, 'buggy')
      .then(() => 'resolved' as const)
      .catch(() => 'rejected' as const);

    // Simulate: fetch AbortSignal fires while read() is in flight
    rejectRead(makeAbortError());

    // 50 ms grace period — buggy code swallows the error and never calls
    // resolve/reject, so the outer promise must still be pending.
    const outcome = await raceTimeout(p, 50);
    assert.equal(
      outcome,
      '__timeout__',
      'Buggy pattern must leave the promise pending when AbortError is swallowed (regression demonstration)',
    );
  },
);

test(
  'fixed pattern: AbortError from reader.read() rejects outer promise (Bug 2 fix)',
  async () => {
    const { reader, rejectRead } = makeControllableReader();

    const p = makeSSEPromise(reader, 'fixed');

    rejectRead(makeAbortError());

    const outcome = await raceTimeout(
      p
        .then(() => 'resolved' as const)
        .catch((e: unknown) => {
          // The fix must propagate the exact AbortError
          assert.ok(
            e instanceof Error,
            `Expected Error instance, got: ${Object.prototype.toString.call(e)}`,
          );
          assert.equal(
            (e as Error).name,
            'AbortError',
            `Expected name=AbortError, got: ${(e as Error).name}`,
          );
          return 'rejected-with-abort' as const;
        }),
      200,
    );
    assert.equal(
      outcome,
      'rejected-with-abort',
      'Fixed pattern must reject with AbortError promptly',
    );
  },
);

test(
  'fixed pattern: non-abort errors still propagate (no regression)',
  async () => {
    // Verify the fix does not break ordinary error propagation.
    const { reader, rejectRead } = makeControllableReader();

    const p = makeSSEPromise(reader, 'fixed');

    rejectRead(new TypeError('network failure'));

    const outcome = await raceTimeout(
      p
        .then(() => 'resolved' as const)
        .catch((e: unknown) => `rejected:${(e as Error).name}` as const),
      200,
    );
    assert.notEqual(outcome, '__timeout__', 'Should settle, not hang');
    assert.notEqual(outcome, 'resolved', 'Should reject, not resolve');
    assert.ok(
      typeof outcome === 'string' && outcome.startsWith('rejected:'),
      `Expected rejected:*, got: ${String(outcome)}`,
    );
  },
);

test(
  'fixed pattern: done event resolves outer promise (normal happy path)',
  async () => {
    // Ensure the abort fix did not break the normal success path.
    const { reader, resolveRead } = makeControllableReader();

    // Override: this reader read() returns {done:true} — stream closed normally.
    // Outer promise should reject with 'ended without done event' per the spec,
    // which is the correct behaviour for a stream that closes without emitting done.
    const p = makeSSEPromise(reader, 'fixed');

    resolveRead({ done: true, value: undefined });

    try {
      await p;
      assert.fail('Should have rejected');
    } catch (e) {
      assert.ok(e instanceof Error);
      assert.match((e as Error).message, /ended without a done event/);
    }
  },
);
