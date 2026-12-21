// Thin client for the Python chess-engine service. The engine (which move to
// play) lives on the server; the browser now owns rules/rendering via chess.js
// so it can show the human's move optimistically before the engine replies.

export type Color = 'white' | 'black';
export type Status = 'playing' | 'checkmate' | 'draw' | 'over';

export interface Square {
  from: string;
  to: string;
}

export interface GameState {
  fen: string;
  history: string[];
  turn: Color;
  humanColor: Color;
  legalTargets: Record<string, string[]>;
  lastMove: Square | null;
  check: boolean;
  checkSquare: string | null;
  status: Status;
  result: string | null;
  humanMove: string | null;
  engineMove: string | null;
  thinkingMs: number | null;
  engineCheckpoint: string | null;
  engineReasoning: string | null;
  /** True when the reasoning trace hit the token budget before committing a
   *  move (no closing </move>) — the trace ends mid-word by design, not a bug. */
  engineReasoningTruncated: boolean;
  /** True when the engine's move was a random-legal fallback (no legal sample
   *  won the vote), not a model decision — the engine played weaker than the
   *  published numbers, and the player should see that. */
  engineFallback: boolean;
}

export interface Health {
  status: string;
  engineReady: boolean;
  model: string | null;
  defaultCheckpoint: string | null;
  error: string | null;
}

export interface Checkpoint {
  id: string;

  label: string | null;

  stage: string | null;

  created: string | null;
  // Metrics are campaign-specific: flat numbers/strings plus optional nested
  // benchmark objects (e.g. wide_bench.greedy.completion_rate, elo_ladder.elo.elo).

  metrics: Record<string, unknown>;

  isDefault: boolean;
  /** True for dual-format ("mix*"-stage) checkpoints that can answer the
   *  CoT "explain this move" prompt. */

  explainCapable?: boolean;
  /** Explanation-quality summary from the explain bench (grounded-claim
   *  rate, hedging share, avg reason chars). `flagged` marks entries whose
   *  explanations are annotator waffle (grounded rate below the server
   *  threshold, or no verifiable claims at all). Null/absent = never scored. */
  explainQuality?: {
    groundedRate: number | null;
    hedgingRate: number | null;
    avgReasonChars: number | null;
    flagged: boolean;
  } | null;
  /** True for retired entries (closed experiments / superseded rungs). They
   *  are excluded from the listing unless includeArchived is requested. */
  archived?: boolean;
  archivedReason?: string | null;
  /** False when the checkpoint's serving backend no longer exists (e.g. a
   *  retired Fireworks deployment) — the picker hides such entries because
   *  playing them can only time out. */
  served?: boolean;
}

export interface CheckpointList {
  default: string | null;
  /** What answers "explain this move" when no checkpoint is requested
   *  (server auto-pick, EXPLAIN_CHECKPOINT_ID override included). */
  explainDefault?: string | null;
  checkpoints: Checkpoint[];
}

// ─── SSE streaming types ────────────────────────────────────────────────────

/** Events emitted by the ``/engine/stream/*`` SSE endpoints. */
export type StreamChunk =
  | { type: 'reasoning_chunk'; text: string }
  | { type: 'reasoning_reset' }                // clear + optionally replace
  | { type: 'done'; state: GameState }
  | { type: 'error'; message: string; code?: string };

// ─── Helpers ────────────────────────────────────────────────────────────────

/** The engine's scale-to-zero GPU deployment is still waking up. The UI shows
 *  a friendly "waking up, try again shortly" message and offers a retry
 *  instead of treating it as a hard failure. */
export class EngineWakingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'EngineWakingError';
  }
}

/** Convert an error response body's detail into the right Error subclass.
 *  The server marks waking failures with `{code: "engine_waking", message}`. */
function errorFromDetail(detail: unknown, fallback: string): Error {
  if (detail && typeof detail === 'object') {
    const d = detail as { code?: string; message?: string };
    if (d.code === 'engine_waking') {
      return new EngineWakingError(d.message ?? fallback);
    }
    if (d.message) return new Error(d.message);
  }
  if (typeof detail === 'string' && detail) return new Error(detail);
  return new Error(fallback);
}

const BASE = import.meta.env.BASE_URL; // ends with "/"

/** Anonymous session id sent with move requests so the server can group the
 *  finished-game records it keeps for training data (task #391). Random,
 *  browser-local, and carries no account or identity information. */
function sessionId(): string | null {
  try {
    const KEY = 'chess-session-id';
    let sid = localStorage.getItem(KEY);
    if (!sid) {
      sid = Math.random().toString(36).slice(2) + Date.now().toString(36);
      localStorage.setItem(KEY, sid);
    }
    return sid;
  } catch {
    return null; // storage blocked — records are simply unattributed
  }
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${BASE}engine/${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail: unknown = null;
    try {
      detail = (await res.json()).detail;
    } catch {
      /* ignore */
    }
    throw errorFromDetail(detail, res.statusText);
  }
  return res.json() as Promise<T>;
}

/**
 * Consume an SSE stream from one of the ``/engine/stream/*`` endpoints.
 *
 * Calls ``onChunk`` for each reasoning chunk and ``onReset`` when the server
 * signals a trace replacement (Fireworks vote correction).  Resolves with the
 * final ``GameState`` from the ``done`` event, or rejects on error.
 *
 * Pass an ``AbortSignal`` to cancel mid-stream (e.g. when the user starts a
 * new game while the engine is still thinking).
 */
async function consumeSSE(
  path: string,
  body: unknown,
  onChunk: (text: string) => void,
  onReset: () => void,
  signal?: AbortSignal,
): Promise<GameState> {
  const res = await fetch(`${BASE}engine/${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok) {
    let detail: unknown = null;
    try {
      detail = (await res.json()).detail;
    } catch {
      /* ignore */
    }
    throw errorFromDetail(detail, res.statusText);
  }

  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  return new Promise<GameState>((resolve, reject) => {
    const pump = (): Promise<void> =>
      reader.read().then(({ done, value }) => {
        if (done) {
          reject(new Error('SSE stream ended without a done event'));
          return;
        }

        buffer += decoder.decode(value, { stream: true });

        // SSE events are separated by double newlines.
        let boundary = buffer.indexOf('\n\n');
        while (boundary !== -1) {
          const eventText = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);

          let dataLine = '';
          for (const line of eventText.split('\n')) {
            if (line.startsWith('data: ')) {
              dataLine += line.slice(6);
            }
          }

          if (dataLine) {
            let chunk: StreamChunk;
            try {
              chunk = JSON.parse(dataLine) as StreamChunk;
            } catch {
              boundary = buffer.indexOf('\n\n');
              continue;
            }

            if (chunk.type === 'reasoning_chunk') {
              onChunk(chunk.text);
            } else if (chunk.type === 'reasoning_reset') {
              onReset();
            } else if (chunk.type === 'done') {
              reader.cancel().catch(() => {});
              resolve(chunk.state);
              return;
            } else if (chunk.type === 'error') {
              reader.cancel().catch(() => {});
              reject(
                chunk.code === 'engine_waking'
                  ? new EngineWakingError(chunk.message)
                  : new Error(chunk.message),
              );
              return;
            }
          }

          boundary = buffer.indexOf('\n\n');
        }

        return pump();
      }).catch((e: unknown) => {
        // Bug 2 fix: always settle the outer promise.
        // The previous code returned undefined for AbortError, leaving the
        // Promise<GameState> permanently pending.  Callers (ChessGame.tsx)
        // already guard with `e.name === 'AbortError'` so rejecting here is safe.
        reject(e);
      });

    pump();
  });
}

// ─── Public API ─────────────────────────────────────────────────────────────

export function newGame(humanColor: Color, checkpointId?: string | null): Promise<GameState> {
  return post<GameState>('new', { humanColor, checkpointId: checkpointId ?? null });
}

export function sendMove(args: {
  history: string[];
  humanColor: Color;
  from: string;
  to: string;
  promotion?: string;
  checkpointId?: string | null;
}): Promise<GameState> {
  return post<GameState>('move', {
    history: args.history,
    humanColor: args.humanColor,
    from: args.from,
    to: args.to,
    promotion: args.promotion ?? null,
    checkpointId: args.checkpointId ?? null,
    sessionId: sessionId(),
  });
}

/**
 * Start a new game via the SSE streaming endpoint.
 *
 * ``onChunk(text)`` is called progressively as reasoning tokens arrive;
 * ``onReset()`` is called when the server corrects the trace (Fireworks vote).
 * Resolves with the final ``GameState`` when done.
 */
export function streamNewGame(
  humanColor: Color,
  checkpointId: string | null | undefined,
  onChunk: (text: string) => void,
  onReset: () => void,
  signal?: AbortSignal,
): Promise<GameState> {
  return consumeSSE(
    'stream/new',
    { humanColor, checkpointId: checkpointId ?? null },
    onChunk,
    onReset,
    signal,
  );
}

/**
 * Send a human move and stream the engine reply via SSE.
 *
 * ``onChunk(text)`` is called progressively as reasoning tokens arrive;
 * ``onReset()`` is called when the server corrects the trace (Fireworks vote).
 * Resolves with the final ``GameState`` when done.
 */
export function streamSendMove(
  args: {
    history: string[];
    humanColor: Color;
    from: string;
    to: string;
    promotion?: string;
    checkpointId?: string | null;
  },
  onChunk: (text: string) => void,
  onReset: () => void,
  signal?: AbortSignal,
): Promise<GameState> {
  return consumeSSE(
    'stream/move',
    {
      history: args.history,
      humanColor: args.humanColor,
      from: args.from,
      to: args.to,
      promotion: args.promotion ?? null,
      checkpointId: args.checkpointId ?? null,
      sessionId: sessionId(),
    },
    onChunk,
    onReset,
    signal,
  );
}

export interface Explanation {
  move: string;
  explanation: string;
  /** False when no explanation sample committed to the same move that was
   *  played — the text still discusses the position, but argues for another
   *  move; the UI captions it honestly. */
  matchesMove: boolean;
  /** True when the server had to resample at a higher temperature because no
   * first-round trace committed to the played move. */
  resampled?: boolean;
  /** True when the explanation was steered: the server prefilled the trace
   * opening committed to the played move and the model finished defending it,
   * rather than choosing the move itself. */
  steered?: boolean;
  truncated: boolean;
  checkpointId: string;
  thinkingMs: number | null;
}

/** Ask a mixed-format checkpoint to explain the last move in `history`.
 *  Runs outside the move-selection path (the move is already played).
 *  `checkpointId` picks which explanation-capable checkpoint answers;
 *  null/undefined means the server's auto-pick default. */
export function explainMove(
  history: string[],
  checkpointId?: string | null,
): Promise<Explanation> {
  return post<Explanation>('explain', { history, checkpointId: checkpointId ?? null });
}

/** The Lichess bot's live human-facing rating (task #358). `available` is
 *  false until the bot has ever run; the UI simply hides the line then. */
export interface LichessChallengeEvent {
  at: string;
  // sent | declined | cancelled_unanswered | rejected_http | game_started |
  // opponent_unavailable | rate_limited
  event: string;
  opponent: string;
  challenge_id: string;
  /** For `rate_limited`: which call Lichess pushed back on. */
  source?: string;
}

export interface LichessChallengesOut {
  enabled: boolean;
  clock?: string;
  rated?: boolean;
  sent_last_hour?: number;
  hourly_cap?: number;
  consecutive_declines?: number;
  current_backoff_secs?: number;
  base_interval_secs?: number;
  /** Lichess's own bot-vs-bot day budget (`bot.vsBot.day`) and today's usage. */
  bot_games_today?: number;
  daily_bot_game_budget?: number;
  budget_exhausted?: boolean;
  /** Our-side HTTP 429s seen this session (0 = Lichess isn't pushing back). */
  rate_limited_429?: number;
  last_429_at?: string | null;
  /** Non-zero while an escalating 429 cool-off is holding sends. */
  cooloff_secs_left?: number;
  /** Last time the daily budget was re-synced from Lichess's own records. */
  budget_synced_at?: string | null;
  pending?: { challenge_id: string; opponent: string; sent_secs_ago: number } | null;
  recent?: LichessChallengeEvent[];
}

export interface LichessRecentGame {
  ts?: string;
  game_id?: string;
  url?: string;
  opponent?: string;
  rated?: boolean;
  speed?: string;
  our_color?: string;
  outcome?: string;
  lichess_status?: string;
  plies?: number;
  playing?: boolean;
}

/** Headline numbers from the Stockfish audit of the bot's own games
 *  (`python -m chess_trainer.lichess_audit`): does the engine convert the
 *  games it wins, not just play good moves? Null until the audit has run. */
export interface LichessAudit {
  generated_at?: string;
  depth?: number;
  games?: number;
  /** Share of games reaching `threshold_cp` that were actually won. */
  conversion_rate?: number | null;
  reached_winning?: number;
  won_from_winning?: number;
  threshold_cp?: number;
  /** Share of plies with a mate in one available where it was played. */
  mate_conversion_rate?: number | null;
  mate_offered?: number;
  mate_delivered?: number;
  blunder_rate?: number | null;
  severe_blunder_rate?: number | null;
  performance_rating?: number | null;
  rated_games?: number;
}

export interface LichessLease {
  instance?: string | null;
  role?: string | null;
  host?: string | null;
  renewed_at?: string | null;
  fresh?: boolean;
  stale_secs?: number;
}

export interface LichessSummary {
  available: boolean;
  /** When `available` is false: true means the bot token is configured and the
   *  bridge just hasn't written its first status update yet (e.g. a freshly
   *  booted deployment); false means the bot was never set up. */
  configured?: boolean;
  lease?: LichessLease | null;
  lease_held_elsewhere?: boolean;
  username?: string;
  url?: string;
  ratings?: Record<string, { rating: number | null; games: number | null; provisional: boolean }>;
  record?: { wins?: number; losses?: number; draws?: number; aborts?: number };
  audit?: LichessAudit | null;
  games?: number;
  state?: string | null;
  stale?: boolean;
  updated_at?: string;
  active_games?: number | null;
  challenges_out?: LichessChallengesOut;
  recent_games?: LichessRecentGame[];
  live_games?: LichessRecentGame[];
  games_source?: 'lichess' | 'local';
}

export async function getLichess(): Promise<LichessSummary> {
  const res = await fetch(`${BASE}engine/lichess`);
  if (!res.ok) return { available: false };
  return res.json() as Promise<LichessSummary>;
}

export async function getHealth(): Promise<Health> {
  const res = await fetch(`${BASE}engine/health`);
  return res.json() as Promise<Health>;
}

export async function listCheckpoints(includeArchived = false): Promise<CheckpointList> {
  const res = await fetch(
    `${BASE}engine/checkpoints${includeArchived ? '?includeArchived=1' : ''}`,
  );
  if (!res.ok) throw new Error(res.statusText);
  return res.json() as Promise<CheckpointList>;
}
