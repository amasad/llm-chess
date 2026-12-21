# Learn analytics events

`src/lib/analytics.ts` is the only analytics integration for this app. It
adds `app: "learn"` to every event and safely no-ops when the injected Umami
tracker is unavailable. Synchronous tracker errors and rejected tracker
promises are ignored so analytics cannot interrupt navigation or reading.
Pageviews remain automatic and are not tracked here.

All content identifiers below come from the generated, validated chapter/module
records. No hrefs, URL queries, hashes, or rendered text are sent.

| Event | Properties | Semantics |
| --- | --- | --- |
| `chapter_navigation` | `direction`: `previous` or `next`; `from_chapter`, `to_chapter`: chapter slugs | A reader clicks the previous/next chapter control. |
| `source_navigation` | `action`: `open`, `previous`, or `next`; `from`: `chapter` or `source`; `source_module`: module slug | A reader opens annotated source from a chapter, or moves between annotated source modules. |
| `play_cta_clicked` | `destination`: `lichess`; `location`: `home_footer` | A reader clicks the external Lichess bot link. |

## Safe runtime checks

After changing the wrapper, run the existing app typecheck:

```sh
pnpm --dir artifacts/learn typecheck
```

Node 24's built-in TypeScript stripping can also exercise the wrapper without
adding a test dependency:

```sh
node --experimental-strip-types --input-type=module <<'EOF'
import assert from 'node:assert/strict';
globalThis.window = {};
const { trackEvent } = await import('./artifacts/learn/src/lib/analytics.ts');
let call;
window.umami = { track: (name, data) => { call = { name, data }; } };
trackEvent('runtime_check', { ok: true });
assert.deepEqual(call.data, { ok: true, app: 'learn' });
window.umami = { track: () => { throw new Error('sync'); } };
assert.doesNotThrow(() => trackEvent('sync_failure'));
window.umami = { track: () => Promise.reject(new Error('async')) };
assert.doesNotThrow(() => trackEvent('async_failure'));
await new Promise((resolve) => setImmediate(resolve));
EOF
```

For a browser smoke check, temporarily stub only the optional tracker in the
devtools console (do not add a script or environment variable), click one
instrumented control, and verify the captured payload includes
`{ app: "learn" }`. Repeat with a stub whose `track` throws and one whose
`track` returns `Promise.reject(new Error("test"))`; navigation should still
complete and the console should have no unhandled rejection. Remove the stubs
when finished. The published app receives the real tracker only after
analytics is enabled in Publishing settings and the app is published.