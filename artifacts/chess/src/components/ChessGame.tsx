import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Chess } from 'chess.js';
import { Chessboard } from 'react-chessboard';
import {
  EngineWakingError,
  explainMove,
  getHealth,
  getLichess,
  listCheckpoints,
  streamNewGame,
  streamSendMove,
  type Checkpoint,
  type Color,
  type Explanation,
  type Health,
  type LichessSummary,
  type Status,
} from '@/lib/chess-api';
import { ComboboxPicker } from '@/components/ui/combobox-picker';
import { checkpointTag } from '@/lib/checkpoint-tag';
import { trackEvent } from '@/lib/analytics';
import { createGameAnalytics } from '@/lib/game-analytics';

/** Small monospace badge showing the checkpoint's short id tag (e.g. "mixf2_sft").
 *  Registry labels for sibling runs often differ only in a tiny suffix, so the
 *  tag is what makes near-identical options tell apart at a glance. */
function TagBadge({ id }: { id: string }) {
  return (
    <span className="shrink-0 rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] font-medium text-muted-foreground">
      {checkpointTag(id)}
    </span>
  );
}

/** Human-friendly label for a checkpoint option. */
function checkpointLabel(cp: Checkpoint): string {
  const base = cp.label?.trim() || cp.id;
  return cp.isDefault ? `${base} (default)` : base;
}

/** A reasoning checkpoint thinks out loud before each move; the UI shows that
 *  trace while you play it. Detected from the registry stage: CoT stages
 *  (cot_sft / cotf_rl / ...), dense enumerate-and-score stages (dense_sft),
 *  and R1-Zero RL stages (r1z_rl), all of which emit <think>…<move>…</move>. */
function isCotCheckpoint(cp: { stage: string | null }): boolean {
  if (!cp.stage) return false;
  const stage = cp.stage.toLowerCase();
  return stage.includes('cot') || stage.includes('dense') || stage.includes('r1z');
}

/** Read a numeric metric from a (possibly nested) registry entry. Each key may
 *  be a dot path like "wide_bench.greedy.completion_rate"; the first key that
 *  resolves to a finite number wins. Tolerates historical key spellings —
 *  trainers renamed some fields across campaigns. */
function metricNumber(metrics: Checkpoint['metrics'], ...keys: string[]): number | null {
  for (const k of keys) {
    let v: unknown = metrics ?? {};
    for (const part of k.split('.')) {
      if (typeof v !== 'object' || v === null) {
        v = undefined;
        break;
      }
      v = (v as Record<string, unknown>)[part];
    }
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return null;
}

/** True when the stored Elo ladder rating was measured under a play style the
 *  app no longer ships (server-side `policy_stale` annotation, task #259). */
export function eloIsStale(metrics: Checkpoint['metrics']): boolean {
  const ladder = (metrics ?? {})['elo_ladder'];
  return (
    typeof ladder === 'object' &&
    ladder !== null &&
    (ladder as Record<string, unknown>)['policy_stale'] === true
  );
}
/** Player-facing strength summary for a checkpoint, e.g.
 *  "40% games completed · survives ~ply 81 · Elo 933".
 *
 *  Registry metrics are heterogeneous (each campaign records its own fields),
 *  so we surface the few that actually mean "how strong is this to play
 *  against" and fall back to a compact dump of whatever short primitives the
 *  entry has (nested objects and long notes are excluded — they'd render as
 *  "[object Object]" or overflow a dropdown subtitle). */
function metricsSummary(metrics: Checkpoint['metrics']): string {
  const parts: string[] = [];
  // Elo is the strongest single signal, and the subtitle line truncates on
  // narrow dropdowns — so it goes first, and the wording stays terse.
  const elo = metricNumber(metrics, 'elo_ladder.elo.elo', 'elo', 'elo_estimate');
  if (elo !== null) {
    // A rating measured under a superseded play style (the server flags it
    // when the ladder's recorded policy no longer matches the shipped one) is
    // shown as historical, not as the engine's current strength.
    parts.push(eloIsStale(metrics) ? `Elo ${Math.round(elo)} (older play style)` : `Elo ${Math.round(elo)}`);
  }
  // The app plays greedy + constrained rescue, so prefer the head-to-head
  // greedy number when present, then the sampled wide-bench one; older
  // entries only have flat completion_rate.
  const completion = metricNumber(
    metrics,
    'wide_bench_h2h.greedy.completion_rate',
    'wide_bench.sampled.completion_rate',
    'completion_rate',
  );
  if (completion !== null) parts.push(`${Math.round(completion * 100)}% completed`);
  const forfeitPly = metricNumber(
    metrics,
    'wide_bench_h2h.greedy.median_forfeit_ply',
    'wide_bench.sampled.median_forfeit_ply',
    'median_forfeit_ply',
    'forfeit_ply_median',
  );
  if (forfeitPly !== null) parts.push(`survives ~ply ${Math.round(forfeitPly)}`);
  if (parts.length > 0) return parts.join(' \u00b7 ');

  // No headline strength metrics recorded — show whatever short facts exist.
  return Object.entries(metrics ?? {})
    .filter(([, v]) => {
      if (v === null || v === undefined) return false;
      if (typeof v === 'number' || typeof v === 'boolean') return true;
      return typeof v === 'string' && v.length <= 40;
    })
    .map(([k, v]) => `${k} ${v}`)
    .join(' \u00b7 ');
}

const PROMO_PIECES: { key: string; glyph: string; label: string }[] = [
  { key: 'q', glyph: '\u265B', label: 'Queen' },
  { key: 'r', glyph: '\u265C', label: 'Rook' },
  { key: 'b', glyph: '\u265D', label: 'Bishop' },
  { key: 'n', glyph: '\u265E', label: 'Knight' },
];

const PIECE_VALUES: Record<string, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
const PIECE_GLYPHS: Record<'w' | 'b', Record<string, string>> = {
  w: { p: '\u2659', n: '\u2658', b: '\u2657', r: '\u2656', q: '\u2655' },
  b: { p: '\u265F', n: '\u265E', b: '\u265D', r: '\u265C', q: '\u265B' },
};

const LIGHT = '#efdfc0';
const DARK = '#9f7b55';

function uciToText(uci: string | null): string {
  if (!uci) return '';
  return `${uci.slice(0, 2)}\u2013${uci.slice(2, 4)}${uci.length > 4 ? '=' + uci[4].toUpperCase() : ''}`;
}

/** Locate the king of the given color ('w' | 'b') for check highlighting. */
function kingSquare(chess: Chess, color: 'w' | 'b'): string | null {
  for (const row of chess.board()) {
    for (const sq of row) {
      if (sq && sq.type === 'k' && sq.color === color) return sq.square;
    }
  }
  return null;
}

interface Outcome {
  status: Status;
  result: string | null;
  check: boolean;
}

/** Derive game outcome locally from a chess.js position (for optimistic UI). */
function localOutcome(chess: Chess): Outcome {
  if (chess.isCheckmate()) {
    return { status: 'checkmate', result: chess.turn() === 'w' ? 'Black wins' : 'White wins', check: true };
  }
  if (chess.isStalemate()) return { status: 'draw', result: 'Draw \u2014 stalemate', check: false };
  if (chess.isDraw()) return { status: 'draw', result: 'Draw', check: false };
  return { status: 'playing', result: null, check: chess.inCheck() };
}

type MaterialSnapshot = {
  white: number;
  black: number;
  capturedByWhite: string[];
  capturedByBlack: string[];
};

/** Replays the authoritative UCI list to count captures, including en passant. */
function materialSnapshot(history: string[], fen: string): MaterialSnapshot {
  const replay = new Chess();
  const capturedByWhite: string[] = [];
  const capturedByBlack: string[] = [];

  for (const uci of history) {
    const turn = replay.turn();
    try {
      const move = replay.move({
        from: uci.slice(0, 2),
        to: uci.slice(2, 4),
        ...(uci.length > 4 ? { promotion: uci[4] } : {}),
      });
      if (move.captured) {
        (turn === 'w' ? capturedByWhite : capturedByBlack).push(move.captured);
      }
    } catch {
      // The server's FEN remains authoritative if a historical move is unavailable.
      break;
    }
  }

  // Use the live board for the score, because it is also correct after a
  // server-confirmed position load or a promotion.
  const board = new Chess(fen).board();
  const score = { white: 0, black: 0 };
  for (const row of board) {
    for (const piece of row) {
      if (piece) score[piece.color === 'w' ? 'white' : 'black'] += PIECE_VALUES[piece.type] ?? 0;
    }
  }
  return { ...score, capturedByWhite, capturedByBlack };
}

function MaterialTracker({ history, fen }: { history: string[]; fen: string }) {
  const material = useMemo(() => materialSnapshot(history, fen), [history, fen]);
  const difference = material.white - material.black;
  const balance =
    difference === 0
      ? 'Even material'
      : difference > 0
        ? `White +${difference}`
        : `Black +${Math.abs(difference)}`;

  const captured = (pieces: string[], color: 'w' | 'b') =>
    pieces.length > 0 ? (
      <span className="ml-1 tracking-tight" aria-label={`${pieces.length} pieces captured`}>
        {pieces.map((piece, index) => (
          <span key={`${piece}-${index}`} className="text-muted-foreground">
            {PIECE_GLYPHS[color][piece]}
          </span>
        ))}
      </span>
    ) : (
      <span className="ml-1 text-muted-foreground/60">—</span>
    );

  return (
    <div
      className="mx-auto w-full max-w-[560px] rounded-xl border border-card-border bg-card px-3 py-2.5 shadow-sm"
      data-testid="material-tracker"
    >
      <div className="mb-2 flex items-center justify-between text-[10px] font-semibold uppercase tracking-[0.16em] text-muted-foreground">
        <span>Material</span>
        <span className="font-mono tracking-normal text-foreground/70">{balance}</span>
      </div>
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-3">
        <div className="min-w-0">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-xs font-semibold">Black</span>
            <span className="font-mono text-sm font-semibold" data-testid="material-black-score">
              {material.black}
            </span>
          </div>
          <div className="mt-1 flex min-h-5 items-center text-lg leading-none" aria-label="Pieces captured by Black">
            {captured(material.capturedByBlack, 'w')}
          </div>
        </div>
        <span className="text-xs text-muted-foreground" aria-hidden="true">
          vs
        </span>
        <div className="min-w-0">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-xs font-semibold">White</span>
            <span className="font-mono text-sm font-semibold" data-testid="material-white-score">
              {material.white}
            </span>
          </div>
          <div
            className="mt-1 flex min-h-5 justify-end text-lg leading-none"
            aria-label="Pieces captured by White"
          >
            {captured(material.capturedByWhite, 'b')}
          </div>
        </div>
      </div>
    </div>
  );
}

export function ChessGame() {
  // URL params for demo/debug: ?cp=<checkpointId>&color=black
  const _urlParams = new URLSearchParams(window.location.search);
  const _cpParam = _urlParams.get('cp');
  const _colorParam = (_urlParams.get('color') === 'black' ? 'black' : null) as Color | null;

  const chessRef = useRef(new Chess());

  const [fen, setFen] = useState(chessRef.current.fen());
  const [humanColor, setHumanColor] = useState<Color>('white');
  const [history, setHistory] = useState<string[]>([]);
  const [lastMove, setLastMove] = useState<{ from: string; to: string } | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [promotion, setPromotion] = useState<{ from: string; to: string } | null>(null);
  const [outcome, setOutcome] = useState<Outcome>({ status: 'playing', result: null, check: false });
  const [engineMove, setEngineMove] = useState<string | null>(null);
  // ?testReasoning=1 pre-seeds reasoning text so the panel can be screenshotted without
  // waiting for a live inference call (development/debug only — not shown in production).
  const [engineReasoning, setEngineReasoning] = useState<string | null>(
    _urlParams.get('testReasoning')
      ? 'The game is in the starting position. e2e4 is the most principled choice, ' +
        'seizing central space and opening lines for the bishop and queen. ' +
        'Black should reply with e5 or the Sicilian.'
      : null,
  );
  // True when the last reasoning trace hit the token budget before committing
  // a move — the UI labels it "cut short" instead of ending mid-word silently.
  const [reasoningTruncated, setReasoningTruncated] = useState(false);
  // True when the engine's move was not a direct model completion (its
  // attempt was illegal, so the server played the model's own highest-scored
  // legal move — or a random one where that rescue is unsupported). Shown as
  // a badge so an assisted move is never mistaken for an unassisted one.
  const [engineFallback, setEngineFallback] = useState(false);
  // Opt-in "explain this move" panel: queries the mixed-format checkpoint's
  // CoT interface *after* a move is played, entirely outside move selection —
  // move latency is unchanged, and nothing is fetched unless the player asks.
  const [explainEnabled, setExplainEnabled] = useState(false);
  // Which explanation-capable checkpoint answers "explain" requests. null =
  // the server's auto-pick default. Persists for the browser session only —
  // switching mid-game just affects subsequent explain requests.
  const [explainCheckpoint, setExplainCheckpoint] = useState<string | null>(() => {
    try {
      return sessionStorage.getItem('explainCheckpoint');
    } catch {
      return null;
    }
  });
  const explainCheckpointRef = useRef<string | null>(explainCheckpoint);
  // The server's auto-pick explanation checkpoint (marked "default" in the picker).
  const [explainDefault, setExplainDefault] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);
  const [thinkingMs, setThinkingMs] = useState<number | null>(null);
  const [thinking, setThinking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // True when the last failure was the scale-to-zero deployment still waking
  // up (not a real error). The UI shows a friendly message + a retry button.
  const [engineWaking, setEngineWaking] = useState(false);
  // Replays the action that hit the waking engine (new game or the last move).
  const retryRef = useRef<(() => void) | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [lichess, setLichess] = useState<LichessSummary | null>(null);

  // Checkpoint selection. `checkpoints` is the list from the engine registry;
  // `selectedCheckpoint` is the player's choice for the *next* new game (session
  // only — on load we always start from the server's pinned default, so a
  // promotion is immediately what everyone faces); `activeCheckpoint` is what
  // the current game is actually playing against and is threaded through move
  // requests.
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([]);
  const [selectedCheckpoint, setSelectedCheckpoint] = useState<string | null>(null);
  const [activeCheckpoint, setActiveCheckpoint] = useState<string | null>(null);
  const selectedCheckpointRef = useRef<string | null>(_cpParam);
  const activeCheckpointRef = useRef<string | null>(null);
  // The server's pinned default checkpoint id, once the registry has loaded.
  // Used to resolve a null selection so the "active" badge is accurate even
  // for games started without a network round-trip.
  const defaultCheckpointRef = useRef<string | null>(null);
  // "Show archived models" toggle: archived (retired) checkpoints are hidden
  // by default; the preference is remembered per browser (localStorage).
  const [showArchived, setShowArchived] = useState<boolean>(() => {
    try {
      return localStorage.getItem('showArchivedCheckpoints') === '1';
    } catch {
      return false;
    }
  });
  const toggleShowArchived = (next: boolean) => {
    setShowArchived(next);
    try {
      if (next) localStorage.setItem('showArchivedCheckpoints', '1');
      else localStorage.removeItem('showArchivedCheckpoints');
    } catch {
      /* private-mode etc. — toggle still holds for this page */
    }
  };

  // Monotonic request id: replies that arrive after a newer request are ignored,
  // so slow/out-of-order responses can never overwrite fresh state.
  const reqId = useRef(0);

  // AbortController for the in-flight SSE stream so we can cancel it cleanly
  // when the user starts a new game while the engine is still thinking.
  const abortRef = useRef<AbortController | null>(null);

  // Authoritative UCI move history. Kept in a ref (mirrored into `history` state)
  // because chess.js `load(fen)` discards its own move stack, so we must not read
  // the pre-move history back out of the chess instance.
  const historyRef = useRef<string[]>([]);
  const observeGameRef = useRef(createGameAnalytics('white'));

  function commitHistory(next: string[]) {
    historyRef.current = next;
    setHistory(next);
  }

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null));
    getLichess().then(setLichess).catch(() => setLichess(null));
  }, []);

  // Load the checkpoint registry once. The dropdown always starts on the
  // server's pinned default: promoting a checkpoint should change what every
  // player faces on their next visit, so no stale local preference overrides it.
  // If a ?cp= URL param is set it takes priority and the default is not applied.
  useEffect(() => {
    listCheckpoints(showArchived)
      .then((list) => {
        // Hide checkpoints whose serving backend no longer exists (e.g. a
        // retired Fireworks deployment) — picking one can only time out.
        // Show newest attempts first so the most recent checkpoint is on top.
        const ordered = [...list.checkpoints]
          .filter((c) => c.served !== false)
          .sort((a, b) => (b.created ?? '').localeCompare(a.created ?? ''));
        setCheckpoints(ordered);
        setExplainDefault(list.explainDefault ?? null);
        // Drop a stale session pick that's no longer explanation-capable.
        if (
          explainCheckpointRef.current &&
          !ordered.some((c) => c.id === explainCheckpointRef.current && c.explainCapable)
        ) {
          explainCheckpointRef.current = null;
          setExplainCheckpoint(null);
        }
        if (list.checkpoints.length === 0) return;
        // ?cp= URL param takes priority; don't clobber it with the server default.
        defaultCheckpointRef.current = list.default;
        if (!_cpParam) {
          selectedCheckpointRef.current = list.default;
          setSelectedCheckpoint(list.default);
        } else {
          setSelectedCheckpoint(_cpParam);
        }
        // The initial game (started before the registry arrived) resolved its
        // checkpoint to null; backfill it with the default so the badge and
        // subsequent move requests name the engine actually being played.
        if (activeCheckpointRef.current === null) {
          activeCheckpointRef.current = selectedCheckpointRef.current ?? list.default;
          setActiveCheckpoint(activeCheckpointRef.current);
        }
      })
      .catch(() => setCheckpoints([]));
  }, [_cpParam, showArchived]);

  const start = useCallback(async (color: Color) => {
    observeGameRef.current = createGameAnalytics(color);
    // Cancel any in-flight SSE stream from a previous game/move.
    abortRef.current?.abort();
    abortRef.current = new AbortController();
    const signal = abortRef.current.signal;

    const id = ++reqId.current;
    setError(null);
    setEngineWaking(false);
    setSelected(null);
    setPromotion(null);
    setEngineMove(null);
    setEngineReasoning(null);
    setReasoningTruncated(false);
    setEngineFallback(false);
    setExplanation(null);
    setExplaining(false);
    setExplainError(null);
    setThinkingMs(null);
    chessRef.current = new Chess();
    setHumanColor(color);
    setFen(chessRef.current.fen());
    commitHistory([]);
    setLastMove(null);
    setOutcome({ status: 'playing', result: null, check: false });
    // Lock in the player's current dropdown choice for this game; move requests
    // reuse it so the whole game is played against the same weights.
    const cp = selectedCheckpointRef.current ?? defaultCheckpointRef.current;
    activeCheckpointRef.current = cp;
    setActiveCheckpoint(cp);
    // The server is stateless (every move request carries the full history),
    // so a new game as White needs no network call: the local reset above IS
    // the new game, and the first move can be played immediately.
    if (color === 'white') {
      setThinking(false);
      return;
    }
    setThinking(true);
    try {
      // Engine opens as White: use the SSE streaming endpoint so reasoning
      // tokens fill in progressively.
      const state = await streamNewGame(
        color,
        cp,
        (text) => {
          if (id !== reqId.current) return;
          setEngineReasoning((prev) => (prev ?? '') + text);
        },
        () => {
          if (id !== reqId.current) return;
          setEngineReasoning(null); // reasoning_reset: clear accumulated trace
        },
        signal,
      );
      if (id !== reqId.current) return;
      if (state.engineCheckpoint) {
        activeCheckpointRef.current = state.engineCheckpoint;
        setActiveCheckpoint(state.engineCheckpoint);
      }
      chessRef.current.load(state.fen);
      setFen(state.fen);
      commitHistory(state.history);
      setLastMove(state.lastMove ? { from: state.lastMove.from, to: state.lastMove.to } : null);
      setEngineMove(state.engineMove);
      // Sync reasoning to final server value (resolves any chunking edge-case).
      if (state.engineReasoning !== null) setEngineReasoning(state.engineReasoning);
      setReasoningTruncated(state.engineReasoningTruncated ?? false);
      setEngineFallback(state.engineFallback ?? false);
      setThinkingMs(state.thinkingMs);
      setOutcome({ status: state.status, result: state.result, check: state.check });
      observeGameRef.current(state);
    } catch (e) {
      if (id !== reqId.current) return;
      if (e instanceof Error && e.name === 'AbortError') return; // intentional cancel
      trackEvent('engine_request_failed', {
        operation: 'start',
        reason: e instanceof EngineWakingError ? 'waking' : 'error',
      });
      if (e instanceof EngineWakingError) {
        setEngineWaking(true);
        retryRef.current = () => void start(color);
      }
      setError((e as Error).message);
    } finally {
      if (id === reqId.current) setThinking(false);
    }
  }, []);

  useEffect(() => {
    start(_colorParam ?? 'white');
  }, [start, _colorParam]);

  // Picking a model applies immediately: it starts a fresh game against the
  // new weights (keeping the current side). If a game is actually underway,
  // ask first — switching opponents mid-game would make the result meaningless.
  function chooseCheckpoint(id: string | null) {
    if (id === selectedCheckpointRef.current) return;
    const inProgress = historyRef.current.length > 0 && outcome.status === 'playing';
    if (
      inProgress &&
      !window.confirm('Start a new game against this model? The current game will be abandoned.')
    ) {
      return;
    }
    selectedCheckpointRef.current = id;
    setSelectedCheckpoint(id);
    void start(humanColor);
  }

  const sideToMove = fen.split(' ')[1] as 'w' | 'b';
  const gameOver = outcome.status !== 'playing';
  const humanTurn = !thinking && !gameOver && sideToMove === humanColor[0];

  const playMove = useCallback(
    async (from: string, to: string, promo?: string) => {
      const chess = chessRef.current;
      const prevFen = chess.fen();
      const prevLast = lastMove;
      const historyBefore = [...historyRef.current];

      let moved;
      try {
        moved = chess.move({ from, to, promotion: promo });
      } catch {
        return; // illegal — ignore
      }
      if (!moved) return;

      // Cancel any in-flight SSE stream (e.g. rapid move after move).
      abortRef.current?.abort();
      abortRef.current = new AbortController();
      const signal = abortRef.current.signal;

      const id = ++reqId.current;
      const humanUci = `${from}${to}${promo ?? ''}`;

      // Optimistic render: show the human move immediately.
      setSelected(null);
      setPromotion(null);
      setError(null);
      setEngineWaking(false);
      setEngineMove(null);
      setEngineReasoning(null); // clear previous reasoning before stream starts
      setReasoningTruncated(false);
      setEngineFallback(false);
      setExplanation(null);
      setExplaining(false);
      setExplainError(null);
      setFen(chess.fen());
      commitHistory([...historyBefore, humanUci]);
      setLastMove({ from, to });
      // Optimistic interim outcome (checkmate/draw text shows instantly even for a
      // game-ending move); the server still confirms the authoritative final state.
      setOutcome(localOutcome(chess));

      setThinking(true);
      try {
        // Use the SSE streaming endpoint so reasoning tokens fill in
        // progressively while the engine thinks.
        const state = await streamSendMove(
          {
            history: historyBefore,
            humanColor,
            from,
            to,
            promotion: promo,
            checkpointId: activeCheckpointRef.current,
          },
          (text) => {
            if (id !== reqId.current) return;
            setEngineReasoning((prev) => (prev ?? '') + text);
          },
          () => {
            if (id !== reqId.current) return;
            setEngineReasoning(null); // reasoning_reset: clear and re-stream winner
          },
          signal,
        );
        if (id !== reqId.current) return;
        // The server names the checkpoint that actually produced the reply —
        // authoritative over any locally resolved default (e.g. a first move
        // sent with checkpointId=null before the registry loaded).
        if (state.engineCheckpoint && state.engineCheckpoint !== activeCheckpointRef.current) {
          activeCheckpointRef.current = state.engineCheckpoint;
          setActiveCheckpoint(state.engineCheckpoint);
        }
        chessRef.current.load(state.fen);
        setFen(state.fen);
        commitHistory(state.history);
        setLastMove(state.lastMove ? { from: state.lastMove.from, to: state.lastMove.to } : null);
        setEngineMove(state.engineMove);
        // Sync reasoning to final server value (resolves any chunking edge-case).
        if (state.engineReasoning !== null) setEngineReasoning(state.engineReasoning);
        setReasoningTruncated(state.engineReasoningTruncated ?? false);
        setEngineFallback(state.engineFallback ?? false);
        setThinkingMs(state.thinkingMs);
        setOutcome({ status: state.status, result: state.result, check: state.check });
        observeGameRef.current(state);
      } catch (e) {
        if (id !== reqId.current) return;
        if (e instanceof Error && e.name === 'AbortError') return; // intentional cancel
        trackEvent('engine_request_failed', {
          operation: 'move',
          reason: e instanceof EngineWakingError ? 'waking' : 'error',
        });
        // Roll back the optimistic move so the board matches reality.
        chessRef.current.load(prevFen);
        setFen(prevFen);
        commitHistory(historyBefore);
        setLastMove(prevLast);
        setOutcome(localOutcome(chessRef.current));
        if (e instanceof EngineWakingError) {
          setEngineWaking(true);
          retryRef.current = () => void playMove(from, to, promo);
        }
        setError((e as Error).message);
      } finally {
        if (id === reqId.current) setThinking(false);
      }
    },
    [humanColor, lastMove],
  );

  // Fetch an explanation for the engine's latest move (the last history entry).
  const requestExplanation = useCallback(async () => {
    const hist = historyRef.current;
    if (hist.length === 0) return;
    const id = reqId.current; // stale if a new move/game starts meanwhile
    setExplaining(true);
    setExplainError(null);
    try {
      const exp = await explainMove(hist, explainCheckpointRef.current);
      if (id !== reqId.current) return;
      setExplanation(exp);
      trackEvent('explanation_completed');
    } catch (e) {
      if (id !== reqId.current) return;
      trackEvent('engine_request_failed', {
        operation: 'explain',
        reason: e instanceof EngineWakingError ? 'waking' : 'error',
      });
      setExplainError(
        e instanceof EngineWakingError
          ? 'The engine is waking up — try again shortly.'
          : (e as Error).message,
      );
    } finally {
      if (id === reqId.current) setExplaining(false);
    }
  }, []);

  // Is this from->to a promotion for the human? (pawn reaching the last rank)
  const isPromotion = useCallback((from: string, to: string): boolean => {
    const move = chessRef.current.moves({ square: from as never, verbose: true }).find((m) => m.to === to);
    return !!move?.promotion;
  }, []);

  const attemptMove = useCallback(
    (from: string, to: string): boolean => {
      const legal = chessRef.current.moves({ square: from as never, verbose: true }).some((m) => m.to === to);
      if (!legal) return false;
      if (isPromotion(from, to)) {
        setPromotion({ from, to });
        return false; // wait for the picker; the piece snaps back until confirmed
      }
      void playMove(from, to);
      return true;
    },
    [isPromotion, playMove],
  );

  const onPieceDrop = useCallback(
    ({ sourceSquare, targetSquare }: { sourceSquare: string; targetSquare: string | null }): boolean => {
      if (!humanTurn || !targetSquare) return false;
      return attemptMove(sourceSquare, targetSquare);
    },
    [humanTurn, attemptMove],
  );

  const onSquareClick = useCallback(
    ({ square, piece }: { square: string; piece: { pieceType: string } | null }): void => {
      if (!humanTurn) return;
      const ownPiece = !!piece && piece.pieceType[0].toLowerCase() === humanColor[0];

      if (!selected) {
        if (ownPiece) setSelected(square);
        return;
      }
      if (square === selected) {
        setSelected(null);
        return;
      }
      const legal = chessRef.current.moves({ square: selected as never, verbose: true }).some((m) => m.to === square);
      if (legal) {
        attemptMove(selected, square);
        return;
      }
      setSelected(ownPiece ? square : null);
    },
    [humanTurn, humanColor, selected, attemptMove],
  );

  const squareStyles = useMemo(() => {
    const chess = chessRef.current;
    const styles: Record<string, React.CSSProperties> = {};
    const highlight = 'rgba(217,164,65,0.42)';

    if (lastMove) {
      styles[lastMove.from] = { background: highlight };
      styles[lastMove.to] = { background: highlight };
    }
    if (outcome.check) {
      const ks = kingSquare(chess, sideToMove);
      if (ks) {
        styles[ks] = {
          ...styles[ks],
          background: 'radial-gradient(circle, rgba(220,60,50,0.8) 0%, rgba(220,60,50,0) 72%)',
        };
      }
    }
    if (selected) {
      styles[selected] = { ...styles[selected], background: 'rgba(46,110,74,0.38)' };
      for (const m of chess.moves({ square: selected as never, verbose: true })) {
        styles[m.to] = {
          ...styles[m.to],
          background: m.captured
            ? 'radial-gradient(circle, rgba(0,0,0,0) 56%, rgba(46,110,74,0.5) 58%)'
            : 'radial-gradient(circle, rgba(46,110,74,0.5) 24%, rgba(0,0,0,0) 26%)',
        };
      }
    }
    return styles;
    // fen is included so styles recompute after every position change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fen, selected, lastMove, outcome.check, sideToMove]);

  const statusText = (() => {
    if (engineWaking) return 'Engine is waking up\u2026';
    if (error) return error;
    if (outcome.status === 'checkmate') return `Checkmate \u2014 ${outcome.result}`;
    if (outcome.status === 'draw') return outcome.result ?? 'Draw';
    if (outcome.status === 'over') return outcome.result ?? 'Game over';
    if (thinking) return humanTurn ? 'Starting\u2026' : 'Engine is thinking\u2026';
    if (outcome.check) return 'Check!';
    return humanTurn ? 'Your move' : 'Engine to move';
  })();

  const movePairs = useMemo(() => {
    const pairs: { n: number; white: string; black: string }[] = [];
    for (let i = 0; i < history.length; i += 2) {
      pairs.push({
        n: i / 2 + 1,
        white: uciToText(history[i]),
        black: history[i + 1] ? uciToText(history[i + 1]) : '',
      });
    }
    return pairs;
  }, [history]);

  return (
    <div className="min-h-screen w-full bg-background text-foreground">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-6 lg:py-10">
        <header className="flex flex-col gap-1">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-2xl">{'\u265E'}</span>
              <h1 className="font-serif text-2xl font-bold tracking-tight sm:text-3xl">The Study</h1>
            </div>
            <a
              href="/learn/"
              className="shrink-0 text-sm font-medium text-muted-foreground underline underline-offset-4 transition-colors hover:text-foreground"
            >
              How it was built &rarr;
            </a>
          </div>
          <p className="text-sm text-muted-foreground">
            Play our trained chess models: the new action-value transformer or the original
            Qwen language models. Curious how? Read the{' '}
            <a href="/learn/" className="underline underline-offset-4 hover:text-foreground">
              full walkthrough
            </a>
            .
          </p>
          {checkpoints.some((cp) => cp.id === 'av_main') && (
            <div className="mt-3 flex flex-wrap items-center gap-3 rounded-lg border border-border bg-muted/40 p-3">
              <button
                type="button"
                data-testid="play-action-value"
                className="rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-60"
                disabled={thinking || activeCheckpoint === 'av_main'}
                onClick={() => chooseCheckpoint('av_main')}
              >
                {activeCheckpoint === 'av_main' ? 'Playing av_main' : 'Play new model'}
              </button>
              <span className="text-xs text-muted-foreground">
                av_main · 6.9M-parameter action-value model · scores legal moves locally, without search.
              </span>
            </div>
          )}
        </header>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
          {/* Board */}
          <div className="flex flex-col gap-3">
            <div className="relative mx-auto w-full max-w-[560px]">
              <div className="overflow-hidden rounded-lg shadow-2xl ring-1 ring-black/10">
                <Chessboard
                  options={{
                    position: fen,
                    boardOrientation: humanColor,
                    onPieceDrop,
                    onSquareClick,
                    allowDragging: humanTurn,
                    squareStyles,
                    lightSquareStyle: { backgroundColor: LIGHT },
                    darkSquareStyle: { backgroundColor: DARK },
                    darkSquareNotationStyle: { color: LIGHT },
                    lightSquareNotationStyle: { color: DARK },
                    animationDurationInMs: 200,
                    id: 'study-board',
                  }}
                />
              </div>

              {/* Promotion picker */}
              {promotion && (
                <div className="absolute inset-0 z-30 flex items-center justify-center bg-black/50 backdrop-blur-sm">
                  <div className="rounded-xl border border-card-border bg-card p-4 shadow-xl">
                    <p className="mb-3 text-center text-sm font-medium">Promote to</p>
                    <div className="flex gap-2">
                      {PROMO_PIECES.map((p) => (
                        <button
                          key={p.key}
                          type="button"
                          onClick={() => playMove(promotion.from, promotion.to, p.key)}
                          className="hover-elevate flex h-14 w-14 items-center justify-center rounded-lg border border-border bg-secondary text-3xl"
                          style={{ color: '#2a2119' }}
                          title={p.label}
                          data-testid={`promote-${p.key}`}
                        >
                          {p.glyph}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
            <MaterialTracker history={history} fen={fen} />
          </div>

          {/* Side panel */}
          <aside className="flex flex-col gap-4">
            <div className="rounded-xl border border-card-border bg-card p-4 shadow-sm">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span
                    className={`inline-block h-2.5 w-2.5 rounded-full ${
                      gameOver ? 'bg-accent' : thinking && !humanTurn ? 'animate-pulse bg-accent' : 'bg-primary'
                    }`}
                  />
                  <span className="font-medium" data-testid="status-text">
                    {statusText}
                  </span>
                </div>
                {thinkingMs != null && !thinking && (
                  <span className="text-xs text-muted-foreground">{(thinkingMs / 1000).toFixed(1)}s</span>
                )}
              </div>
              {engineWaking && (
                <div
                  className="mt-3 rounded-lg border border-accent/40 bg-accent/10 p-3 text-xs text-muted-foreground"
                  data-testid="engine-waking-banner"
                >
                  <p>
                    {error ??
                      'The engine is waking up from idle \u2014 this can take a minute or two.'}
                  </p>
                  <button
                    type="button"
                    onClick={() => {
                      setEngineWaking(false);
                      setError(null);
                      retryRef.current?.();
                    }}
                    disabled={thinking}
                    className="mt-2 rounded-md bg-primary px-3 py-1.5 font-medium text-primary-foreground transition-opacity hover:opacity-90 disabled:opacity-50"
                    data-testid="button-retry-waking"
                  >
                    Try again
                  </button>
                </div>
              )}
              <div className="mt-3 flex items-center gap-2 text-xs text-muted-foreground">
                <span>You play</span>
                <span className="font-semibold capitalize text-foreground">{humanColor}</span>
                {engineMove && (
                  <span className="ml-auto">
                    Engine: <span className="font-mono text-foreground">{uciToText(engineMove)}</span>
                    {engineFallback && (
                      <span
                        className="ml-2 rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-600 dark:text-amber-400"
                        data-testid="engine-fallback-badge"
                        title="The engine's own attempt was illegal, so the server scored every legal move with the model and played its highest-ranked one."
                      >
                        Assisted move
                      </span>
                    )}
                  </span>
                )}
              </div>
              {activeCheckpoint &&
                (() => {
                  const facing = checkpoints.find((c) => c.id === activeCheckpoint) ?? {
                    id: activeCheckpoint,
                    label: null,
                    stage: null,
                    created: null,
                    metrics: {},
                    isDefault: false,
                  };
                  const cot = isCotCheckpoint(facing);
                  return (
                    <>
                      <div className="mt-1 flex items-center gap-2 text-xs text-muted-foreground">
                        <span>Facing</span>
                        <TagBadge id={facing.id} />
                        <span className="font-semibold text-foreground" data-testid="active-checkpoint">
                          {checkpointLabel(facing)}
                        </span>
                        {cot && (
                          <span className="rounded bg-accent/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-accent">
                            Reasoning
                          </span>
                        )}
                      </div>
                      {facing.isDefault && lichess?.available && lichess.url && (
                        <div
                          className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground"
                          data-testid="lichess-rating"
                        >
                          <span>Lichess rating vs humans:</span>
                          {(() => {
                            const order = ['rapid', 'classical', 'blitz', 'correspondence'];
                            const key = order.find((k) => lichess.ratings?.[k]?.rating != null);
                            const r = key ? lichess.ratings?.[key] : null;
                            return r ? (
                              <span className="font-semibold text-foreground">
                                {r.rating}
                                {r.provisional ? '?' : ''} ({key}, over {lichess.games ?? 0} game
                                {(lichess.games ?? 0) === 1 ? '' : 's'})
                              </span>
                            ) : (
                              <span className="font-semibold text-foreground">
                                unrated so far ({lichess.games ?? 0} games)
                              </span>
                            );
                          })()}
                          <a
                            href={lichess.url}
                            target="_blank"
                            rel="noreferrer"
                            className="underline decoration-dotted underline-offset-2 hover:text-foreground"
                            data-testid="link-lichess-profile"
                          >
                            @{lichess.username} on Lichess
                          </a>
                        </div>
                      )}
                      {cot && !engineReasoning && !engineMove && (
                        <p className="mt-2 text-xs text-muted-foreground">
                          This engine thinks out loud &mdash; its reasoning will appear here after each
                          move (it takes a few seconds longer to move).
                        </p>
                      )}
                      {cot && !engineReasoning && engineMove && (
                        <div
                          className="mt-3 rounded-lg border border-card-border bg-muted/40 p-3"
                          data-testid="engine-reasoning-none"
                        >
                          <p className="mb-1 text-xs font-semibold text-muted-foreground">
                            Engine reasoning &middot; {uciToText(engineMove)}
                          </p>
                          <p className="text-xs leading-relaxed text-muted-foreground">
                            The engine played this one on instinct &mdash; it didn&rsquo;t spell out its
                            reasoning this turn.
                          </p>
                        </div>
                      )}
                      {engineReasoning && (
                        <div className="mt-3 rounded-lg border border-card-border bg-muted/40 p-3">
                          <p className="mb-1 text-xs font-semibold text-muted-foreground">
                            Engine reasoning{engineMove ? ` \u00b7 ${uciToText(engineMove)}` : ' \u00b7 thinking\u2026'}
                          </p>
                          <p
                            className="max-h-48 overflow-y-auto whitespace-pre-line text-xs leading-relaxed text-foreground"
                            data-testid="engine-reasoning"
                          >
                            {engineReasoning}
                            {reasoningTruncated && !thinking && (
                              <span className="text-muted-foreground">&hellip;</span>
                            )}
                            {thinking && !engineMove && (
                              <span
                                className="ml-0.5 inline-block h-3 w-0.5 translate-y-0.5 animate-pulse bg-current opacity-70"
                                aria-hidden="true"
                              />
                            )}
                          </p>
                          {reasoningTruncated && !thinking && (
                            <p
                              className="mt-2 flex items-center gap-1.5 text-[11px] italic text-muted-foreground"
                              data-testid="reasoning-truncated"
                            >
                              <span className="rounded bg-muted px-1.5 py-0.5 font-medium not-italic">
                                Reasoning cut short
                              </span>
                              the engine ran out of thinking tokens before finishing this thought.
                            </p>
                          )}
                        </div>
                      )}
                    </>
                  );
                })()}

              {/* Opt-in "explain this move" panel. Only offered for terse
                  engines (reasoning engines already narrate every move) —
                  explanations come from the mixed-format checkpoint via a
                  separate request after the move is played. */}
              {(() => {
                const facing = checkpoints.find((c) => c.id === activeCheckpoint);
                if (facing && isCotCheckpoint(facing)) return null;
                return (
                  <div className="mt-3 border-t border-border/60 pt-3">
                    <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
                      <input
                        type="checkbox"
                        checked={explainEnabled}
                        onChange={(e) => {
                          setExplainEnabled(e.target.checked);
                          if (!e.target.checked) {
                            setExplanation(null);
                            setExplainError(null);
                          }
                        }}
                        className="h-3.5 w-3.5 accent-[#2e6e4a]"
                        data-testid="toggle-explain"
                      />
                      <span>
                        Explain moves{' '}
                        <span className="text-muted-foreground/70">
                          (asks the reasoning model afterwards &mdash; doesn&rsquo;t change play)
                        </span>
                      </span>
                    </label>
                    {explainEnabled &&
                      (() => {
                        // Archived entries never appear in the explain picker
                        // (the show-archived toggle is for opponents only).
                        // Best-grounded explainers first (matches the server's
                        // auto-pick ranking); unscored entries sort last.
                        const explainable = checkpoints
                          .filter((c) => c.explainCapable && !c.archived)
                          .sort(
                            (a, b) =>
                              (b.explainQuality?.groundedRate ?? -1) -
                              (a.explainQuality?.groundedRate ?? -1),
                          );
                        if (explainable.length < 2) return null;
                        const chooseExplain = (v: string) => {
                          // Picking the server default stores null so the session
                          // keeps following the server's auto-pick if it changes.
                          const next = v === explainDefault ? null : v;
                          explainCheckpointRef.current = next;
                          setExplainCheckpoint(next);
                          setExplanation(null);
                          setExplainError(null);
                          try {
                            if (next) sessionStorage.setItem('explainCheckpoint', next);
                            else sessionStorage.removeItem('explainCheckpoint');
                          } catch {
                            /* private-mode etc. — selection still holds for this page */
                          }
                        };
                        return (
                          <div className="mt-2">
                            <label
                              className="mb-1 block text-xs text-muted-foreground"
                              htmlFor="explain-checkpoint-select"
                            >
                              Explanation model
                            </label>
                            <ComboboxPicker
                              id="explain-checkpoint-select"
                              testId="select-explain-checkpoint"
                              value={explainCheckpoint ?? explainDefault}
                              onValueChange={chooseExplain}
                              placeholder="Choose an explanation model"
                              searchPlaceholder="Search models…"
                              emptyText="No matching models."
                              items={explainable.map((cp) => {
                                const isExplainDefault = cp.id === explainDefault;
                                const q = cp.explainQuality ?? null;
                                // Explanation-quality caption: grounded-claim %
                                // from the explain bench; flagged = waffle.
                                const qualityText =
                                  q === null
                                    ? 'explanations unscored'
                                    : q.flagged
                                      ? q.groundedRate === null
                                        ? '⚠ no checkable claims'
                                        : `⚠ ${Math.round(q.groundedRate * 100)}% grounded — often ungrounded`
                                      : `${Math.round((q.groundedRate ?? 0) * 100)}% grounded claims`;
                                return {
                                  value: cp.id,
                                  testId: `explain-checkpoint-${cp.id}`,
                                  searchText: [cp.label ?? '', cp.stage ?? '', cp.id]
                                    .filter(Boolean)
                                    .join(' '),
                                  triggerLabel:
                                    `${checkpointTag(cp.id)} · ` +
                                    (cp.label?.trim() || cp.id) +
                                    (isExplainDefault ? ' (default)' : ''),
                                  subtitle:
                                    qualityText +
                                    (cp.created
                                      ? ` · ${cp.stage ?? ''} · ${cp.created.slice(0, 10)}`
                                      : cp.stage
                                        ? ` · ${cp.stage}`
                                        : ''),
                                  label: (
                                    <>
                                      <TagBadge id={cp.id} />
                                      {cp.label?.trim() || cp.id}
                                      {isExplainDefault && (
                                        <span className="rounded bg-primary/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-primary">
                                          Default
                                        </span>
                                      )}
                                      {q !== null && (
                                        <span
                                          className={
                                            'rounded px-1.5 py-0.5 text-[10px] font-medium ' +
                                            (q.flagged
                                              ? 'bg-amber-500/15 text-amber-600 dark:text-amber-400'
                                              : 'bg-muted text-muted-foreground')
                                          }
                                          data-testid={`explain-quality-${cp.id}`}
                                        >
                                          {q.flagged
                                            ? '⚠ ungrounded'
                                            : `${Math.round((q.groundedRate ?? 0) * 100)}% grounded`}
                                        </span>
                                      )}
                                    </>
                                  ),
                                };
                              })}
                            />
                          </div>
                        );
                      })()}
                    {explainEnabled && engineMove && !thinking && (
                      <div className="mt-2">
                        {!explanation && !explaining && (
                          <button
                            type="button"
                            onClick={() => void requestExplanation()}
                            className="hover-elevate rounded-md border border-border bg-secondary px-3 py-1.5 text-xs font-medium text-secondary-foreground"
                            data-testid="button-explain-move"
                          >
                            Explain {uciToText(engineMove)}
                          </button>
                        )}
                        {explaining && (
                          <p className="text-xs text-muted-foreground" data-testid="explain-loading">
                            <span className="animate-pulse">Asking the engine why&hellip;</span>
                          </p>
                        )}
                        {explainError && !explaining && (
                          <p className="mt-1 text-xs text-destructive" data-testid="explain-error">
                            {explainError}{' '}
                            <button
                              type="button"
                              onClick={() => void requestExplanation()}
                              className="underline underline-offset-2"
                            >
                              Retry
                            </button>
                          </p>
                        )}
                        {explanation && !explaining && (
                          <div
                            className="rounded-lg border border-card-border bg-muted/40 p-3"
                            data-testid="explain-panel"
                          >
                            <p className="mb-1 text-xs font-semibold text-muted-foreground">
                              Why {uciToText(explanation.move)}?
                            </p>
                            {explanation.matchesMove ? (
                              <>
                                <p className="max-h-48 overflow-y-auto whitespace-pre-line text-xs leading-relaxed text-foreground">
                                  {explanation.explanation}
                                  {explanation.truncated && (
                                    <span className="text-muted-foreground">&hellip;</span>
                                  )}
                                </p>
                                {explanation.steered && (
                                  <p
                                    className="mt-2 text-[11px] italic text-muted-foreground"
                                    data-testid="explain-steered"
                                  >
                                    The model was asked to defend this move &mdash; left to its own
                                    devices it preferred a different one.
                                  </p>
                                )}
                              </>
                            ) : (
                              <p
                                className="text-[11px] italic text-muted-foreground"
                                data-testid="explain-mismatch"
                              >
                                The reasoning model kept arguing for a different move here, even
                                after resampling &mdash; rather than show you an argument for a
                                move that wasn&apos;t played, no explanation is shown.
                              </p>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                    {explainEnabled && !engineMove && (
                      <p className="mt-1 text-xs text-muted-foreground">
                        After the engine moves, you can ask it to explain.
                      </p>
                    )}
                  </div>
                );
              })()}
            </div>

            {/* Controls */}
            <div className="rounded-xl border border-card-border bg-card p-4 shadow-sm">
              <p className="mb-2 text-sm font-medium">New game</p>

              {checkpoints.length > 0 && (
                <div className="mb-3">
                  <label className="mb-1 block text-xs text-muted-foreground" htmlFor="checkpoint-select">
                    Opponent checkpoint
                  </label>
                  <ComboboxPicker
                    id="checkpoint-select"
                    testId="select-checkpoint"
                    value={selectedCheckpoint}
                    onValueChange={(v) => chooseCheckpoint(v)}
                    placeholder="Choose a checkpoint"
                    searchPlaceholder="Search checkpoints…"
                    emptyText="No matching checkpoints."
                    items={checkpoints.map((cp) => {
                      const metrics = metricsSummary(cp.metrics);
                      const label = checkpointLabel(cp);
                      return {
                        value: cp.id,
                        testId: `checkpoint-${cp.id}`,
                        searchText: [label, cp.stage ?? '', metrics, cp.id]
                          .filter(Boolean)
                          .join(' '),
                        triggerLabel: `${checkpointTag(cp.id)} · ${label}`,
                        subtitle: metrics || undefined,
                        label: (
                          <>
                            <TagBadge id={cp.id} />
                            {cp.label?.trim() || cp.id}
                            {cp.isDefault && (
                              <span className="rounded bg-primary/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-primary">
                                Default
                              </span>
                            )}
                            {isCotCheckpoint(cp) && (
                              <span className="rounded bg-accent/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-accent">
                                Reasoning
                              </span>
                            )}
                            {cp.archived && (
                              <span
                                className="rounded bg-muted px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-muted-foreground"
                                title={cp.archivedReason ?? 'Retired checkpoint'}
                              >
                                Archived
                              </span>
                            )}
                          </>
                        ),
                      };
                    })}
                  />
                  <label className="mt-1.5 flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
                    <input
                      type="checkbox"
                      checked={showArchived}
                      onChange={(e) => toggleShowArchived(e.target.checked)}
                      data-testid="checkbox-show-archived"
                      className="h-3.5 w-3.5 accent-primary"
                    />
                    Show archived models
                  </label>
                  <p className="mt-1 text-xs text-muted-foreground">
                    Picking a model starts a fresh game against it right away.
                  </p>
                </div>
              )}

              {checkpoints.length === 0 && (
                <p className="mb-3 text-xs text-muted-foreground" data-testid="no-checkpoints">
                  No trained checkpoints available yet &mdash; playing the built-in engine.
                </p>
              )}

              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => start('white')}
                  className="hover-elevate rounded-lg border border-primary-border bg-primary px-3 py-2 text-sm font-medium text-primary-foreground"
                  data-testid="button-play-white"
                >
                  Play as White
                </button>
                <button
                  type="button"
                  onClick={() => start('black')}
                  className="hover-elevate rounded-lg border border-border bg-secondary px-3 py-2 text-sm font-medium text-secondary-foreground"
                  data-testid="button-play-black"
                >
                  Play as Black
                </button>
              </div>
            </div>

            {/* Move list */}
            <div className="flex min-h-[160px] flex-1 flex-col rounded-xl border border-card-border bg-card p-4 shadow-sm">
              <p className="mb-2 text-sm font-medium">Moves</p>
              <div className="flex-1 overflow-y-auto pr-1" style={{ maxHeight: 280 }}>
                {movePairs.length === 0 ? (
                  <p className="text-sm text-muted-foreground">No moves yet.</p>
                ) : (
                  <table className="w-full text-sm">
                    <tbody>
                      {movePairs.map((p) => (
                        <tr key={p.n} className="border-b border-border/50 last:border-0">
                          <td className="w-8 py-1 pr-2 text-right font-mono text-xs text-muted-foreground">{p.n}.</td>
                          <td className="py-1 font-mono">{p.white}</td>
                          <td className="py-1 font-mono">{p.black}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </div>

            {health && !health.engineReady && (
              <div className="rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
                {health.error ?? 'Engine not loaded \u2014 moves will be random.'}
              </div>
            )}
          </aside>
        </div>
      </div>
    </div>
  );
}
