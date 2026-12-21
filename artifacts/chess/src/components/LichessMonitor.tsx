import { useEffect, useState } from 'react';
import {
  getLichess,
  type LichessSummary,
  type LichessChallengeEvent,
  type LichessRecentGame,
} from '@/lib/chess-api';

/** Live monitor for the Lichess bot bridge: connection state, ratings,
 *  win/loss record, the outgoing-challenge loop (sends, declines, backoff),
 *  and recent finished games. Polls the engine API every 15s. */

const POLL_MS = 15_000;

function timeAgo(iso?: string | null): string {
  if (!iso) return '—';
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return '—';
  const s = Math.max(0, (Date.now() - t) / 1000);
  if (s < 60) return `${Math.round(s)}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}

/** A rate in 0..1 as a percentage; em-dash when the audit had no sample. */
function pct(x?: number | null): string {
  return x == null ? '—' : `${Math.round(100 * x)}%`;
}

function Dot({ ok }: { ok: boolean }) {
  return (
    <span
      className={`inline-block h-2.5 w-2.5 rounded-full ${ok ? 'bg-green-500' : 'bg-amber-500'}`}
    />
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-border bg-card p-4">
      <h3 className="mb-3 text-sm font-semibold text-foreground">{title}</h3>
      {children}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex flex-col">
      <span className="text-xs text-muted-foreground">{label}</span>
      <span className="text-sm font-medium text-foreground">{value}</span>
    </div>
  );
}

/** Any Lichess username → clickable profile link. */
function UserLink({ name, className }: { name?: string | null; className?: string }) {
  if (!name) return <>?</>;
  return (
    <a
      href={`https://lichess.org/@/${encodeURIComponent(name)}`}
      target="_blank"
      rel="noreferrer"
      className={className ?? 'text-primary underline'}
      data-testid={`link-user-${name}`}
    >
      {name}
    </a>
  );
}

const EVENT_LABEL: Record<string, string> = {
  sent: 'Challenge sent',
  declined: 'Declined by opponent',
  cancelled_unanswered: 'Cancelled (no answer)',
  rejected_http: 'Rejected by Lichess',
  opponent_unavailable: 'Opponent unavailable (their daily limit)',
  game_started: 'Game started',
  rate_limited: 'Rate limited by Lichess (429)',
};

const EVENT_COLOR: Record<string, string> = {
  sent: 'text-foreground',
  declined: 'text-amber-500',
  cancelled_unanswered: 'text-muted-foreground',
  rejected_http: 'text-red-500',
  opponent_unavailable: 'text-muted-foreground',
  game_started: 'text-green-500',
  rate_limited: 'text-red-500',
};

const OUTCOME_COLOR: Record<string, string> = {
  win: 'text-green-500',
  loss: 'text-red-500',
  draw: 'text-amber-500',
  abort: 'text-muted-foreground',
};

export function LichessMonitor() {
  const [data, setData] = useState<LichessSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const pull = () =>
      getLichess()
        .then((d) => {
          if (alive) {
            setData(d);
            setError(null);
          }
        })
        .catch((e) => alive && setError(String(e)));
    pull();
    const id = setInterval(pull, POLL_MS);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  if (error) {
    return (
      <div className="mx-auto max-w-3xl p-6 text-sm text-red-500" data-testid="lichess-monitor-error">
        Could not reach the engine API: {error}
      </div>
    );
  }
  if (!data) {
    return (
      <div className="mx-auto max-w-3xl p-6 text-sm text-muted-foreground">Loading…</div>
    );
  }
  if (!data.available) {
    return (
      <div className="mx-auto max-w-3xl p-6" data-testid="lichess-monitor-unavailable">
        <Section title="Lichess bot">
          {data.configured ? (
            <p className="text-sm text-muted-foreground" data-testid="bot-starting">
              <Dot ok={false} /> Bot starting — the bridge hasn&apos;t connected to Lichess
              yet. This state clears once it writes its first status update.
            </p>
          ) : (
            <p className="text-sm text-muted-foreground">
              The Lichess bot has never run. Set <code>LICHESS_BOT_TOKEN</code> and start the
              Lichess Bot workflow (see <code>chess-trainer/LICHESS_BOT.md</code>).
            </p>
          )}
        </Section>
      </div>
    );
  }

  const alive = !data.stale && data.state !== 'failed';
  const rec = data.record ?? {};
  const co = data.challenges_out ?? { enabled: false };
  const lease = data.lease;
  const heldElsewhere = Boolean(data.lease_held_elsewhere);
  // Finishing metrics from the offline Stockfish audit (task #387): the win/
  // loss record says what happened, this says whether it should have.
  const audit = data.audit;

  return (
    <div className="mx-auto grid max-w-3xl gap-4 p-4 md:p-6" data-testid="lichess-monitor">
      <Section title="Bot status">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat
            label="Bridge"
            value={
              <span className="inline-flex items-center gap-1.5" data-testid="bot-liveness">
                <Dot ok={alive || heldElsewhere} />{' '}
                {alive
                  ? 'online'
                  : heldElsewhere
                    ? `playing from ${lease?.role ?? 'other'} instance`
                    : 'stale / offline'}
              </span>
            }
          />
          <Stat
            label="Account lease"
            value={
              lease ? (
                <span data-testid="bot-lease">
                  {lease.fresh ? (
                    <>
                      held by <b>{lease.role ?? '?'}</b>
                      {data.username && (
                        <>
                          {' '}(<UserLink name={data.username} />)
                        </>
                      )}
                      {heldElsewhere && (
                        <span className="text-muted-foreground"> (not this instance)</span>
                      )}
                    </>
                  ) : (
                    <span className="text-muted-foreground">stale (no live holder)</span>
                  )}
                </span>
              ) : (
                <span className="text-muted-foreground" data-testid="bot-lease">
                  — (leasing off)
                </span>
              )
            }
          />
          <Stat
            label="Account"
            value={data.username ? <UserLink name={data.username} /> : '—'}
          />
          <Stat label="Active games" value={data.active_games ?? 0} />
          <Stat label="Last update" value={timeAgo(data.updated_at)} />
        </div>
        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label="Wins" value={rec.wins ?? 0} />
          <Stat label="Losses" value={rec.losses ?? 0} />
          <Stat label="Draws" value={rec.draws ?? 0} />
          <Stat label="Aborts" value={rec.aborts ?? 0} />
        </div>
        {audit && (
          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <Stat
              label={`Converted (+${audit.threshold_cp ?? 300})`}
              value={
                <span data-testid="audit-conversion">
                  {pct(audit.conversion_rate)}
                  <span className="text-muted-foreground">
                    {' '}· {audit.won_from_winning ?? 0}/{audit.reached_winning ?? 0}
                  </span>
                </span>
              }
            />
            <Stat
              label="Mate-in-1 taken"
              value={
                <span data-testid="audit-mate-conversion">
                  {pct(audit.mate_conversion_rate)}
                  <span className="text-muted-foreground">
                    {' '}· {audit.mate_delivered ?? 0}/{audit.mate_offered ?? 0}
                  </span>
                </span>
              }
            />
            <Stat label="Blunder rate" value={pct(audit.blunder_rate)} />
            <Stat
              label="Performance"
              value={audit.performance_rating ?? '—'}
            />
            <p
              className="col-span-2 text-xs text-muted-foreground sm:col-span-4"
              data-testid="audit-provenance"
            >
              Stockfish audit of {audit.games ?? 0} games at depth {audit.depth ?? '?'},{' '}
              {timeAgo(audit.generated_at)} (
              <code>python -m chess_trainer.lichess_audit</code>).
            </p>
          </div>
        )}
        {data.ratings && Object.keys(data.ratings).length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {Object.entries(data.ratings).map(([speed, r]) => (
              <span
                key={speed}
                className="rounded-md border border-border bg-background px-2 py-1 text-xs"
                data-testid={`rating-${speed}`}
              >
                {speed}: <b>{r.rating ?? '—'}{r.provisional ? '?' : ''}</b>
                {r.games != null && <span className="text-muted-foreground"> · {r.games}g</span>}
              </span>
            ))}
          </div>
        )}
      </Section>

      <Section title="Outgoing challenges">
        {!co.enabled ? (
          <p className="text-sm text-muted-foreground" data-testid="challenges-disabled">
            Off — the bot only answers incoming challenges. Enable with{' '}
            <code>LICHESS_CHALLENGE_OUT=1</code> on the Lichess Bot workflow.
          </p>
        ) : (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Stat
                label="Sent (last hour)"
                value={`${co.sent_last_hour ?? 0} / ${co.hourly_cap ?? '—'}`}
              />
              <Stat
                label="Clock"
                value={`${co.clock ?? '—'} ${co.rated ? 'rated' : 'casual'}`}
              />
              <Stat label="Declines in a row" value={co.consecutive_declines ?? 0} />
              <Stat
                label="Current pacing"
                value={
                  co.current_backoff_secs ? (
                    <span data-testid="challenge-pacing">
                      every ≥ {Math.round(co.current_backoff_secs)}s
                      {co.base_interval_secs != null &&
                        Math.round(co.current_backoff_secs) >
                          Math.round(co.base_interval_secs) && (
                          <span className="text-muted-foreground">
                            {' '}(base {Math.round(co.base_interval_secs)}s)
                          </span>
                        )}
                    </span>
                  ) : (
                    '—'
                  )
                }
              />
              {/* Lichess's own bot-vs-bot day budget is the real ceiling, and
                  429s are the only sign we are pushing too hard (task #402). */}
              <Stat
                label="Bot games today"
                value={
                  co.daily_bot_game_budget ? (
                    <span data-testid="challenge-budget">
                      {co.bot_games_today ?? 0} / {co.daily_bot_game_budget}
                      {co.budget_exhausted && (
                        <span className="text-amber-500"> · paused till 00:00 UTC</span>
                      )}
                    </span>
                  ) : (
                    <span data-testid="challenge-budget">{co.bot_games_today ?? 0} (no cap)</span>
                  )
                }
              />
              <Stat
                label="Rate limits (429)"
                value={
                  <span
                    className={co.rate_limited_429 ? 'text-red-500' : undefined}
                    data-testid="challenge-429s"
                  >
                    {co.rate_limited_429 ?? 0}
                    {co.last_429_at && (
                      <span className="text-muted-foreground"> · {timeAgo(co.last_429_at)}</span>
                    )}
                    {(co.cooloff_secs_left ?? 0) > 0 && (
                      <span className="text-red-500" data-testid="challenge-cooloff">
                        {' '}· cooling off {Math.round(co.cooloff_secs_left! / 60)}m
                      </span>
                    )}
                  </span>
                }
              />
            </div>
            {co.pending && (
              <p className="mt-3 text-sm" data-testid="pending-challenge">
                <Dot ok /> Waiting on <b><UserLink name={co.pending.opponent} /></b>{' '}
                <span className="text-muted-foreground">
                  ({co.pending.sent_secs_ago}s, auto-cancels if unanswered)
                </span>
              </p>
            )}
            <ul className="mt-3 divide-y divide-border" data-testid="challenge-events">
              {(co.recent ?? []).length === 0 && (
                <li className="py-2 text-sm text-muted-foreground">No outgoing challenges yet.</li>
              )}
              {(co.recent ?? []).map((ev: LichessChallengeEvent, i) => (
                <li key={`${ev.at}-${i}`} className="flex items-center justify-between py-1.5 text-sm">
                  <span className={EVENT_COLOR[ev.event] ?? 'text-foreground'}>
                    {EVENT_LABEL[ev.event] ?? ev.event}
                    {ev.opponent && (
                      <span className="text-muted-foreground">
                        {' '}· <UserLink name={ev.opponent} className="underline" />
                      </span>
                    )}
                    {!ev.opponent && ev.source && (
                      <span className="text-muted-foreground"> · {ev.source}</span>
                    )}
                  </span>
                  <span className="text-xs text-muted-foreground">{timeAgo(ev.at)}</span>
                </li>
              ))}
            </ul>
          </>
        )}
      </Section>

      {(data.live_games ?? []).length > 0 && (
        <Section title="Playing now">
          <ul className="divide-y divide-border" data-testid="live-games">
            {(data.live_games ?? []).map((g: LichessRecentGame, i) => (
              <li key={g.game_id ?? i} className="flex items-center justify-between py-1.5 text-sm">
                <span className="inline-flex items-center gap-1.5">
                  <Dot ok />{' '}
                  <span>
                    vs <UserLink name={g.opponent} />{' '}
                    <span className="text-muted-foreground">
                      · {g.speed ?? '?'}{g.rated ? ' · rated' : ' · casual'}
                      {g.plies != null && <> · {g.plies} plies</>}
                      {g.our_color && <> · we're {g.our_color}</>}
                    </span>
                  </span>
                </span>
                {g.url && (
                  <a
                    href={g.url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-primary underline"
                    data-testid={`link-watch-${g.game_id}`}
                  >
                    watch live
                  </a>
                )}
              </li>
            ))}
          </ul>
        </Section>
      )}

      <Section title="Recent games">
        <ul className="divide-y divide-border" data-testid="recent-games">
          {(data.recent_games ?? []).length === 0 && (
            <li className="py-2 text-sm text-muted-foreground">No finished games yet.</li>
          )}
          {(data.recent_games ?? []).map((g: LichessRecentGame, i) => (
            <li key={g.game_id ?? i} className="flex items-center justify-between py-1.5 text-sm">
              <span>
                <b className={OUTCOME_COLOR[g.outcome ?? ''] ?? ''}>{g.outcome ?? '?'}</b>
                <span className="text-muted-foreground">
                  {' '}vs <UserLink name={g.opponent} className="underline" /> · {g.speed ?? '?'}
                  {g.rated ? ' · rated' : ' · casual'} · {g.plies ?? '?'} plies
                </span>
              </span>
              <span className="flex items-center gap-2 text-xs text-muted-foreground">
                {timeAgo(g.ts)}
                {g.url && (
                  <a href={g.url} target="_blank" rel="noreferrer" className="text-primary underline">
                    view
                  </a>
                )}
              </span>
            </li>
          ))}
        </ul>
      </Section>
    </div>
  );
}
