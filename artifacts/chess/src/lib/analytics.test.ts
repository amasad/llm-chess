import assert from 'node:assert/strict';
import { afterEach, test } from 'node:test';
import { trackEvent } from './analytics.ts';
import { createGameAnalytics } from './game-analytics.ts';

type Event = { name: string; data?: Record<string, string | number | boolean> };
const browser = globalThis as typeof globalThis & { window?: Window };
afterEach(() => { delete browser.window; });

function recorder() {
  const events: Event[] = [];
  browser.window = {
    umami: { track: (name, data) => { events.push({ name, data }); } },
  } as Window;
  return events;
}

test('tracking is safe without a browser or injected tracker', () => {
  trackEvent('example');
  browser.window = {} as Window;
  trackEvent('example');
});

test('tracking failures, including rejected promises, do not escape', async () => {
  browser.window = { umami: { track: () => { throw new Error('offline'); } } } as Window;
  trackEvent('example');
  browser.window.umami!.track = () => Promise.reject(new Error('offline'));
  trackEvent('example');
  await new Promise((resolve) => setImmediate(resolve));
});

test('wrapper adds the app dimension without changing caller data', () => {
  const events = recorder();
  const data = { operation: 'move' };
  trackEvent('engine_request_failed', data);
  assert.deepEqual(events, [{ name: 'engine_request_failed', data: { operation: 'move', app: 'chess' } }]);
  assert.deepEqual(data, { operation: 'move' });
});

test('only confirmed play starts a game; terminal events are deduplicated', () => {
  const events = recorder();
  const observe = createGameAnalytics('white');
  observe({ history: [], status: 'playing', result: null });
  assert.equal(events.length, 0);
  observe({ history: ['e2e4', 'e7e5'], status: 'playing', result: null });
  observe({ history: ['e2e4', 'e7e5'], status: 'playing', result: null });
  const terminal = { history: ['e2e4', 'e7e5', 'd1h5'], status: 'checkmate' as const, result: '1-0' };
  observe(terminal);
  observe(terminal);
  assert.deepEqual(events.map((e) => e.name), ['game_started', 'game_completed']);
  assert.deepEqual(events[1].data, { app: 'chess', human_color: 'white', result: 'won', status: 'checkmate', plies: 3 });
  assert.ok(!JSON.stringify(events).includes('e2e4'));
});

test('new games reset deduplication and results follow the human perspective', () => {
  const events = recorder();
  for (const [result, expected] of [['0-1', 'won'], ['1-0', 'lost'], ['1/2-1/2', 'draw'], ['unexpected free text', 'other']]) {
    createGameAnalytics('black')({ history: ['x'], status: 'over', result });
    assert.equal(events.at(-1)?.data?.result, expected);
  }
  assert.equal(events.filter((e) => e.name === 'game_started').length, 4);
  assert.ok(!JSON.stringify(events).includes('unexpected free text'));
});