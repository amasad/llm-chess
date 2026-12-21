import { useCallback, useEffect, useRef, useState } from 'react';
import { Chessboard } from 'react-chessboard';
import { ArrowLeftRight } from 'lucide-react';
import { listCheckpoints, type Checkpoint } from '@/lib/chess-api';
import { eloIsStale } from '@/components/ChessGame';
import {
  arenaStep,
  getArenaConfig,
  type ArenaConfig,
  type ArenaMove,
  type ArenaState,
  type Participant,
  type ParticipantType,
  type Side,
} from '@/lib/arena-api';
import { ComboboxPicker } from '@/components/ui/combobox-picker';
import { checkpointTag } from '@/lib/checkpoint-tag';
import { trackEvent } from '@/lib/analytics';

const LIGHT = '#efdfc0';
const DARK = '#9f7b55';
const STEP_DELAY_MS = 350;

/** Human-friendly label for a checkpoint option (mirrors ChessGame). */
function checkpointLabel(cp: Checkpoint): string {
  const base = cp.label?.trim() || cp.id;
  return cp.isDefault ? `${base} (default)` : base;
}

/** Read a numeric metric from a (possibly nested) registry entry. */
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

/** Short strength subtitle for the checkpoint picker (Elo + stage). */
function checkpointSubtitle(cp: Checkpoint): string | undefined {
  const parts: string[] = [];
  const elo = metricNumber(cp.metrics, 'elo_ladder.elo.elo', 'elo', 'elo_estimate');
  if (elo !== null) {
    parts.push(eloIsStale(cp.metrics) ? `Elo ${Math.round(elo)} (older play style)` : `Elo ${Math.round(elo)}`);
  }
  if (cp.stage) parts.push(cp.stage);
  return parts.length ? parts.join(' \u00b7 ') : undefined;
}

interface LogEntry extends ArenaMove {
  ply: number; // 1-based
}

interface Score {
  white: number;
  black: number;
  draws: number;
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

function requestFailureCategory(error: unknown): 'network' | 'timeout' | 'server' | 'unknown' {
  const message = error instanceof Error ? error.message.toLowerCase() : String(error).toLowerCase();
  if (message.includes('timeout')) return 'timeout';
  if (message.includes('failed to fetch') || message.includes('network')) return 'network';
  if (/\b[45]\d{2}\b/.test(message)) return 'server';
  return 'unknown';
}

/** Badge for how a move was produced -- honesty first: a random rescue must
 *  never read as model strength. */
function SourceBadge({ m }: { m: ArenaMove }) {
  if (m.source === 'fallback') {
    return (
      <span
        className="rounded bg-destructive/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-destructive"
        title={m.detail ?? 'All attempts illegal; a random legal move was played.'}
      >
        rescue
      </span>
    );
  }
  if ((m.participant === 'gpt' || m.participant === 'claude') && m.attempts > 1) {
    return (
      <span
        className="rounded bg-accent/15 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-accent"
        title={`Needed ${m.attempts} attempts (illegal tries were corrected).`}
      >
        retry ×{m.attempts - 1}
      </span>
    );
  }
  return null;
}

const TYPE_OPTIONS: { value: ParticipantType; label: string }[] = [
  { value: 'engine', label: 'Our engine' },
  { value: 'gpt', label: 'GPT' },
  { value: 'claude', label: 'Claude' },
  { value: 'stockfish', label: 'Stockfish' },
];

/** One side's picker card: participant type + type-specific sub-picker.
 *  Top-level (not nested in ArenaGame) so React doesn't remount it — and drop
 *  popover/focus state — on every parent re-render. */
function SidePicker({
  side,
  value,
  onChange,
  running,
  config,
  checkpoints,
  defaultCheckpoint,
  showArchived,
  onToggleArchived,
}: {
  side: Side;
  value: Participant;
  onChange: (p: Participant) => void;
  running: boolean;
  config: ArenaConfig | null;
  checkpoints: Checkpoint[];
  defaultCheckpoint: string | null;
  showArchived: boolean;
  onToggleArchived: (next: boolean) => void;
}) {
  return (
    <div>
      <p className="mb-1 text-xs font-medium capitalize text-muted-foreground">{side}</p>
      <div className="mb-2 grid grid-cols-2 gap-1">
        {TYPE_OPTIONS.map((opt) => (
          <button
            key={opt.value}
            type="button"
            disabled={running}
            onClick={() => {
              if (opt.value === value.type) return;
              if (opt.value === 'engine')
                onChange({ type: 'engine', checkpointId: defaultCheckpoint });
              else if (opt.value === 'gpt') onChange({ type: 'gpt', model: config?.defaultModel ?? null });
              else if (opt.value === 'claude')
                onChange({ type: 'claude', model: config?.defaultClaudeModel ?? null });
              else
                onChange({
                  type: 'stockfish',
                  level: config?.defaultStockfishLevel ?? 'skill-0',
                });
            }}
            className={`hover-elevate rounded-lg border px-1.5 py-1.5 text-xs font-medium ${
              value.type === opt.value
                ? 'border-primary-border bg-primary text-primary-foreground'
                : 'border-border bg-secondary text-secondary-foreground'
            }`}
            data-testid={`button-${side}-type-${opt.value}`}
          >
            {opt.label}
          </button>
        ))}
      </div>
      {value.type === 'engine' && (
        <>
          <ComboboxPicker
            id={`arena-${side}-checkpoint`}
            testId={`select-${side}-checkpoint`}
            value={value.checkpointId ?? null}
            onValueChange={(v) => onChange({ type: 'engine', checkpointId: v })}
            disabled={running}
            placeholder="Pinned default"
            searchPlaceholder="Search checkpoints…"
            emptyText="No matching checkpoints."
            items={checkpoints.map((cp) => ({
              value: cp.id,
              searchText: [checkpointLabel(cp), cp.stage ?? '', cp.id].filter(Boolean).join(' '),
              triggerLabel: `${checkpointTag(cp.id)} · ${checkpointLabel(cp)}`,
              label: (
                <>
                  <span className="shrink-0 rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] font-medium text-muted-foreground">
                    {checkpointTag(cp.id)}
                  </span>
                  {checkpointLabel(cp)}
                  {cp.archived && (
                    <span
                      className="rounded bg-muted px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-muted-foreground"
                      title={cp.archivedReason ?? 'Retired checkpoint'}
                    >
                      archived
                    </span>
                  )}
                </>
              ),
              subtitle: checkpointSubtitle(cp),
            }))}
          />
          <label className="mt-1.5 flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
            <input
              type="checkbox"
              checked={showArchived}
              onChange={(e) => onToggleArchived(e.target.checked)}
              data-testid={`checkbox-${side}-show-archived`}
              className="h-3.5 w-3.5 accent-primary"
            />
            Show archived models
          </label>
        </>
      )}
      {value.type === 'gpt' && (
        <>
          <ComboboxPicker
            id={`arena-${side}-model`}
            testId={`select-${side}-model`}
            value={value.model ?? null}
            onValueChange={(v) => onChange({ type: 'gpt', model: v })}
            disabled={running || !config?.gptAvailable}
            placeholder="GPT model"
            searchPlaceholder="Search models…"
            emptyText="No matching models."
            items={(config?.models ?? []).map((m) => {
              const measured = config?.gptElo?.[m];
              return {
                value: m,
                searchText: m,
                label: m,
                // Measured on the calibrated ladder (gpt_elo), never a guess.
                subtitle: measured?.elo != null ? `Elo ${Math.round(measured.elo)} (measured)` : undefined,
              };
            })}
          />
          <p className="mt-1 text-xs text-muted-foreground">
            {(() => {
              const measured = value.model ? config?.gptElo?.[value.model] : undefined;
              return measured?.display
                ? `Ladder-measured Elo ${measured.display}. Uses your OpenAI key.`
                : 'Uses your OpenAI key; bigger models cost more per game.';
            })()}
          </p>
        </>
      )}
      {value.type === 'claude' && (
        <>
          <ComboboxPicker
            id={`arena-${side}-claude-model`}
            testId={`select-${side}-claude-model`}
            value={value.model ?? null}
            onValueChange={(v) => onChange({ type: 'claude', model: v })}
            disabled={running || !(config?.claudeAvailable || config?.openrouterAvailable)}
            placeholder="Claude model"
            searchPlaceholder="Search models…"
            emptyText="No matching models."
            items={[
              // Newest generations first (served via OpenRouter), then the
              // Anthropic-gateway catalog.
              ...(config?.openrouterClaudeModels ?? []).map((m) => ({
                value: m,
                searchText: `anthropic claude openrouter ${m}`,
                label: m.replace(/^anthropic\//, ''),
                subtitle: 'Anthropic · via OpenRouter',
              })),
              ...(config?.claudeModels ?? []).map((m) => ({
                value: m,
                searchText: `anthropic claude ${m}`,
                label: m,
                subtitle: m.includes('opus')
                  ? 'Anthropic · Opus'
                  : m.includes('sonnet')
                    ? 'Anthropic · Sonnet'
                    : 'Anthropic · Haiku',
              })),
            ]}
          />
          <p className="mt-1 text-xs text-muted-foreground">
            {value.model?.includes('/')
              ? 'Served via OpenRouter on Replit’s AI gateway — no personal key needed; each game spends Replit credits.'
              : 'Runs on Replit’s AI gateway — no Anthropic key needed; each game spends Replit credits.'}
          </p>
        </>
      )}
      {value.type === 'stockfish' && (
        <ComboboxPicker
          id={`arena-${side}-level`}
          testId={`select-${side}-level`}
          value={value.level ?? null}
          onValueChange={(v) => onChange({ type: 'stockfish', level: v })}
          disabled={running}
          placeholder="Stockfish level"
          searchPlaceholder="Search levels…"
          emptyText="No matching levels."
          items={(config?.stockfishLevels ?? []).map((l) => ({
            value: l.id,
            searchText: `${l.label} ${l.elo}`,
            label: l.label,
            subtitle: `${l.eloCalibrated ? 'Elo' : '~Elo'} ${l.elo}`,
          }))}
        />
      )}
    </div>
  );
}

export function ArenaGame() {
  const [config, setConfig] = useState<ArenaConfig | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([]);
  const [defaultCheckpoint, setDefaultCheckpoint] = useState<string | null>(null);
  // "Show archived models" toggle, shared by both side pickers and remembered
  // per browser (localStorage) — e.g. pitting retired scaling rungs head-to-head.
  const [showArchived, setShowArchived] = useState<boolean>(() => {
    try {
      return localStorage.getItem('showArchivedCheckpoints') === '1';
    } catch {
      return false;
    }
  });
  const toggleShowArchived = useCallback((next: boolean) => {
    setShowArchived(next);
    try {
      if (next) localStorage.setItem('showArchivedCheckpoints', '1');
      else localStorage.removeItem('showArchivedCheckpoints');
    } catch {
      /* private-mode etc. — toggle still holds for this page */
    }
  }, []);

  const [white, setWhite] = useState<Participant>({ type: 'engine' });
  const [black, setBlack] = useState<Participant>({ type: 'gpt' });

  const [fen, setFen] = useState('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1');
  const [lastMove, setLastMove] = useState<{ from: string; to: string } | null>(null);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [state, setState] = useState<ArenaState | null>(null);
  const [running, setRunning] = useState(false);
  const [started, setStarted] = useState(false);
  const [thinking, setThinking] = useState<Side | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [score, setScore] = useState<Score>({ white: 0, black: 0, draws: 0 });

  // The authoritative UCI history lives in a ref (chess.js load() wipes its own
  // move stack, and state updates lag the loop). The loop generation counter
  // invalidates in-flight requests when the user stops or restarts.
  const historyRef = useRef<string[]>([]);
  const runningRef = useRef(false);
  const gen = useRef(0);
  const logRef = useRef<HTMLDivElement | null>(null);
  const analyticsGameRef = useRef<{
    whiteType: ParticipantType;
    blackType: ParticipantType;
    started: boolean;
    completed: boolean;
  } | null>(null);

  useEffect(() => {
    getArenaConfig()
      .then((c) => {
        setConfig(c);
        setBlack((b) => {
          if (b.model) return b;
          if (b.type === 'gpt') return { ...b, model: c.defaultModel };
          if (b.type === 'claude') return { ...b, model: c.defaultClaudeModel ?? null };
          return b;
        });
      })
      .catch((e) => setConfigError(e instanceof Error ? e.message : String(e)));
  }, []);

  // Refetched when the "Show archived models" toggle changes.
  useEffect(() => {
    listCheckpoints(showArchived)
      .then((l) => {
        // Hide checkpoints whose serving backend is gone — playing them times out.
        setCheckpoints(l.checkpoints.filter((c) => c.served !== false));
        setDefaultCheckpoint(l.default);
        setWhite((w) =>
          w.type === 'engine' && !w.checkpointId ? { ...w, checkpointId: l.default } : w,
        );
      })
      .catch(() => {
        /* engine side falls back to the pinned default server-side */
      });
  }, [showArchived]);

  useEffect(() => {
    // Scroll only the move-log container, never the page. scrollIntoView()
    // walks ancestor scrollports, so it yanked the whole window on every ply.
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [log.length]);

  const stop = useCallback(() => {
    // Strict pause: bump the generation so an in-flight step's response is
    // discarded rather than applied after the user hit Pause. The server is
    // stateless, so the dropped ply simply gets re-requested on resume.
    gen.current += 1;
    runningRef.current = false;
    setRunning(false);
    setThinking(null);
  }, []);

  // If the component unmounts mid-game (e.g. switching back to the Play tab),
  // kill the loop -- otherwise it would keep stepping (and spending OpenAI
  // calls) invisibly in the background.
  useEffect(() => {
    return () => {
      gen.current += 1;
      runningRef.current = false;
    };
  }, []);

  /** Fill in server defaults so labels and requests stay consistent. */
  const resolve = useCallback(
    (p: Participant): Participant => {
      if (p.type === 'engine') return { type: 'engine', checkpointId: p.checkpointId ?? null };
      if (p.type === 'gpt') return { type: 'gpt', model: p.model ?? config?.defaultModel ?? null };
      if (p.type === 'claude')
        return { type: 'claude', model: p.model ?? config?.defaultClaudeModel ?? null };
      return {
        type: 'stockfish',
        level: p.level ?? config?.defaultStockfishLevel ?? 'skill-0',
      };
    },
    [config],
  );

  const participantName = useCallback(
    (p: Participant): string => {
      if (p.type === 'engine') {
        const cp = checkpoints.find((c) => c.id === (p.checkpointId ?? defaultCheckpoint));
        return cp ? checkpointLabel(cp) : 'Our engine';
      }
      if (p.type === 'gpt') return p.model ?? config?.defaultModel ?? 'GPT';
      if (p.type === 'claude') return p.model ?? config?.defaultClaudeModel ?? 'Claude';
      const lvl = config?.stockfishLevels?.find(
        (l) => l.id === (p.level ?? config?.defaultStockfishLevel),
      );
      return lvl ? lvl.label : 'Stockfish';
    },
    [checkpoints, defaultCheckpoint, config],
  );

  const runLoop = useCallback(
    async (w: Participant, b: Participant) => {
      const myGen = ++gen.current;
      runningRef.current = true;
      setRunning(true);
      setError(null);
      try {
        for (;;) {
          if (!runningRef.current || gen.current !== myGen) return;
          const turn: Side = historyRef.current.length % 2 === 0 ? 'white' : 'black';
          setThinking(turn);
          const st = await arenaStep({
            history: historyRef.current,
            white: w,
            black: b,
          });
          if (gen.current !== myGen) return; // superseded by stop/new game
          historyRef.current = st.history;
          setFen(st.fen);
          setLastMove(st.lastMove);
          setState(st);
          setThinking(null);
          const analyticsGame = analyticsGameRef.current;
          if (analyticsGame && !analyticsGame.started) {
            analyticsGame.started = true;
            trackEvent('arena_started', {
              white_type: analyticsGame.whiteType,
              black_type: analyticsGame.blackType,
            });
          }
          if (st.move) {
            const entry: LogEntry = { ...st.move, ply: st.history.length };
            setLog((l) => [...l, entry]);
          }
          if (st.status !== 'playing') {
            setScore((s) => ({
              white: s.white + (st.winner === 'white' ? 1 : 0),
              black: s.black + (st.winner === 'black' ? 1 : 0),
              draws: s.draws + (st.winner === null ? 1 : 0),
            }));
            if (analyticsGame && !analyticsGame.completed) {
              analyticsGame.completed = true;
              trackEvent('arena_completed', {
                white_type: analyticsGame.whiteType,
                black_type: analyticsGame.blackType,
                outcome: st.winner ?? 'draw',
                plies: st.history.length,
              });
            }
            return;
          }
          await sleep(STEP_DELAY_MS);
        }
      } catch (e) {
        if (gen.current === myGen) {
          setError(e instanceof Error ? e.message : String(e));
          const analyticsGame = analyticsGameRef.current;
          if (analyticsGame) {
            trackEvent('arena_request_failed', {
              white_type: analyticsGame.whiteType,
              black_type: analyticsGame.blackType,
              category: requestFailureCategory(e),
            });
          }
        }
      } finally {
        if (gen.current === myGen) {
          runningRef.current = false;
          setRunning(false);
          setThinking(null);
        }
      }
    },
    [],
  );

  const startGame = useCallback(() => {
    gen.current += 1; // invalidate any in-flight step
    const nextWhite = resolve(white);
    const nextBlack = resolve(black);
    analyticsGameRef.current = {
      whiteType: nextWhite.type,
      blackType: nextBlack.type,
      started: false,
      completed: false,
    };
    historyRef.current = [];
    setFen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1');
    setLastMove(null);
    setLog([]);
    setState(null);
    setStarted(true);
    void runLoop(nextWhite, nextBlack);
  }, [white, black, resolve, runLoop]);

  const resume = useCallback(() => {
    if (state && state.status !== 'playing') return;
    void runLoop(resolve(white), resolve(black));
  }, [white, black, resolve, runLoop, state]);

  const swapSides = useCallback(() => {
    setWhite(black);
    setBlack(white);
  }, [white, black]);

  const gameOver = state !== null && state.status !== 'playing';
  const gptInvolved = white.type === 'gpt' || black.type === 'gpt';
  const claudeInvolved = white.type === 'claude' || black.type === 'claude';
  /** Selected Claude models route by id: `anthropic/...` goes via OpenRouter. */
  const usesOpenrouter = (p: Participant) =>
    p.type === 'claude' && (p.model ?? config?.defaultClaudeModel ?? '').includes('/');
  const usesGateway = (p: Participant) => p.type === 'claude' && !usesOpenrouter(p);
  const gatewayClaudeInvolved = usesGateway(white) || usesGateway(black);
  const openrouterInvolved = usesOpenrouter(white) || usesOpenrouter(black);
  const canStart =
    !running &&
    !(gptInvolved && config !== null && !config.gptAvailable) &&
    !(gatewayClaudeInvolved && config !== null && !config.claudeAvailable) &&
    !(openrouterInvolved && config !== null && !config.openrouterAvailable);
  const fallbacks = log.reduce(
    (acc, m) => {
      acc[m.side] += m.source === 'fallback' ? 1 : 0;
      return acc;
    },
    { white: 0, black: 0 } as Record<Side, number>,
  );

  const squareStyles: Record<string, React.CSSProperties> = {};
  if (lastMove) {
    squareStyles[lastMove.from] = { backgroundColor: 'rgba(255, 213, 105, 0.55)' };
    squareStyles[lastMove.to] = { backgroundColor: 'rgba(255, 213, 105, 0.75)' };
  }

  const whiteName = participantName(white);
  const blackName = participantName(black);
  /** Short mover tag for the log rows. */
  const moverTag = (m: ArenaMove): string =>
    m.participant === 'engine'
      ? 'engine'
      : m.participant === 'gpt'
        ? 'GPT'
        : m.participant === 'claude'
          ? 'Claude'
          : 'SF';

  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-4 p-4 md:p-6">
      <header>
        <h1 className="text-xl font-semibold">Arena: anything vs. anything</h1>
        <p className="text-sm text-muted-foreground">
          Pick any two players — our engine at any checkpoint, a GPT or Claude model, or
          Stockfish at a preset level — and watch them play a full game, move by move. Both chat
          models get the identical prompt and {config?.attemptsPerMove ?? 3} attempts to correct
          an illegal try; if a side still can&rsquo;t produce a legal move, a random one is
          played and flagged as a rescue &mdash; so what you see is honest.
        </p>
      </header>

      {configError && (
        <div className="rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
          Arena unavailable: {configError}
        </div>
      )}
      {gptInvolved && config && !config.gptAvailable && (
        <div className="rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
          {config.error ?? 'GPT opponent is not configured.'} Pick a non-GPT player for that side,
          or configure the key.
        </div>
      )}
      {gatewayClaudeInvolved && config && !config.claudeAvailable && (
        <div className="rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
          {config.claudeError ?? 'Claude opponent is not configured.'} Pick another player for
          that side, or set up the Anthropic AI integration.
        </div>
      )}
      {openrouterInvolved && config && !config.openrouterAvailable && (
        <div className="rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
          {config.openrouterError ?? 'This Claude model needs the OpenRouter AI integration.'}{' '}
          Pick a Claude 4.x model (Anthropic gateway) instead, or set up the OpenRouter AI
          integration.
        </div>
      )}

      <div className="flex flex-col gap-6 md:flex-row">
        {/* Board */}
        <div className="w-full md:max-w-[480px]">
          <div className="rounded-xl border border-card-border bg-card p-3 shadow-sm">
            <Chessboard
              options={{
                position: fen,
                allowDragging: false,
                squareStyles,
                lightSquareStyle: { backgroundColor: LIGHT },
                darkSquareStyle: { backgroundColor: DARK },
                darkSquareNotationStyle: { color: LIGHT },
                lightSquareNotationStyle: { color: DARK },
                animationDurationInMs: 150,
                id: 'arena-board',
              }}
            />
          </div>

          {/* Status strip */}
          <div className="mt-3 rounded-xl border border-card-border bg-card p-3 text-sm shadow-sm">
            {gameOver ? (
              <p className="font-semibold" data-testid="arena-result">
                {state?.result}
              </p>
            ) : thinking ? (
              <p className="flex items-center gap-2" data-testid="arena-thinking">
                <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-accent" />
                {thinking === 'white' ? whiteName : blackName} ({thinking}) is thinking…
              </p>
            ) : started ? (
              <p className="text-muted-foreground">Paused.</p>
            ) : (
              <p className="text-muted-foreground">Pick two players and start a game.</p>
            )}
            <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
              <span data-testid="arena-plies">Plies: {historyRef.current.length}</span>
              <span data-testid="arena-score">
                Session — White {score.white} · Black {score.black} · Draws {score.draws}
              </span>
              {(fallbacks.white > 0 || fallbacks.black > 0) && (
                <span data-testid="arena-fallbacks">
                  Rescues — white {fallbacks.white} · black {fallbacks.black}
                </span>
              )}
            </div>
          </div>

          {error && (
            <div className="mt-3 flex items-center justify-between gap-3 rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
              <span>{error}</span>
              <button
                type="button"
                onClick={resume}
                className="hover-elevate shrink-0 rounded-lg border border-border bg-secondary px-2 py-1 font-medium text-secondary-foreground"
                data-testid="button-arena-retry"
              >
                Resume
              </button>
            </div>
          )}
        </div>

        {/* Sidebar */}
        <aside className="flex w-full flex-col gap-4 md:w-80">
          <div className="rounded-xl border border-card-border bg-card p-4 shadow-sm">
            <div className="mb-2 flex items-center justify-between">
              <p className="text-sm font-medium">Matchup</p>
              <button
                type="button"
                onClick={swapSides}
                disabled={running}
                title="Swap colors"
                className="hover-elevate flex items-center gap-1 rounded-lg border border-border bg-secondary px-2 py-1 text-xs font-medium text-secondary-foreground disabled:opacity-50"
                data-testid="button-arena-swap"
              >
                <ArrowLeftRight className="h-3 w-3" /> Swap
              </button>
            </div>

            <div className="flex flex-col gap-3">
              <SidePicker
                side="white"
                value={white}
                onChange={setWhite}
                running={running}
                config={config}
                checkpoints={checkpoints}
                defaultCheckpoint={defaultCheckpoint}
                showArchived={showArchived}
                onToggleArchived={toggleShowArchived}
              />
              <SidePicker
                side="black"
                value={black}
                onChange={setBlack}
                running={running}
                config={config}
                checkpoints={checkpoints}
                defaultCheckpoint={defaultCheckpoint}
                showArchived={showArchived}
                onToggleArchived={toggleShowArchived}
              />
            </div>

            <div className="mt-4 grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={startGame}
                disabled={!canStart}
                className="hover-elevate rounded-lg border border-primary-border bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
                data-testid="button-arena-start"
              >
                {started ? 'New game' : 'Start game'}
              </button>
              {running ? (
                <button
                  type="button"
                  onClick={stop}
                  className="hover-elevate rounded-lg border border-border bg-secondary px-3 py-2 text-sm font-medium text-secondary-foreground"
                  data-testid="button-arena-stop"
                >
                  Pause
                </button>
              ) : (
                <button
                  type="button"
                  onClick={resume}
                  disabled={!started || gameOver}
                  className="hover-elevate rounded-lg border border-border bg-secondary px-3 py-2 text-sm font-medium text-secondary-foreground disabled:opacity-50"
                  data-testid="button-arena-resume"
                >
                  Resume
                </button>
              )}
            </div>
          </div>

          {/* Move log */}
          <div className="flex min-h-[200px] flex-1 flex-col rounded-xl border border-card-border bg-card p-4 shadow-sm">
            <p className="mb-2 text-sm font-medium">Moves</p>
            <div ref={logRef} className="flex-1 overflow-y-auto pr-1" style={{ maxHeight: 360 }}>
              {log.length === 0 ? (
                <p className="text-sm text-muted-foreground">No moves yet.</p>
              ) : (
                <table className="w-full text-sm">
                  <tbody>
                    {log.map((m) => (
                      <tr key={m.ply} className="border-b border-border/50 last:border-0">
                        <td className="w-8 py-1 pr-2 text-right font-mono text-xs text-muted-foreground">
                          {Math.ceil(m.ply / 2)}
                          {m.side === 'white' ? '.' : '…'}
                        </td>
                        <td className="w-14 py-1 text-xs text-muted-foreground" title={m.model ?? undefined}>
                          {moverTag(m)}
                        </td>
                        <td className="py-1 font-mono">{m.san}</td>
                        <td className="py-1 text-right">
                          <SourceBadge m={m} />
                        </td>
                        <td className="w-14 py-1 text-right font-mono text-[10px] text-muted-foreground">
                          {(m.thinkingMs / 1000).toFixed(1)}s
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
