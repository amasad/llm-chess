import { useState } from 'react';
import { Link } from 'wouter';
import { ArrowDown, ArrowUp, ArrowUpDown } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { benchmarks, type BenchmarkRow } from '@/lib/content';

function pct(x: number | null | undefined, digits = 0): string {
  return x == null ? '—' : `${(100 * x).toFixed(digits)}%`;
}

function num(x: number | null | undefined): string {
  return x == null ? '—' : String(Math.round(x));
}

function fmtDate(iso: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
}

/** Highest of the recorded match scores for a row (greedy/sampled/top-level). */
function matchScoreOf(r: BenchmarkRow): number | null {
  const vals = [
    r.matchScore,
    r.wideBench?.greedy?.match_score,
    r.wideBench?.sampled?.match_score,
  ].filter((x): x is number => x != null);
  return vals.length ? Math.max(...vals) : null;
}

type SortKey = 'created' | 'elo' | 'greedyComp' | 'sampledComp' | 'matchScore';
type SortDir = 'asc' | 'desc';

function sortValue(r: BenchmarkRow, key: SortKey): number | null {
  switch (key) {
    case 'created': {
      if (!r.created) return null;
      const t = new Date(r.created).getTime();
      return Number.isNaN(t) ? null : t;
    }
    case 'elo':
      return r.elo?.elo ?? null;
    case 'greedyComp':
      return r.wideBench?.greedy?.completion_rate ?? null;
    case 'sampledComp':
      return r.wideBench?.sampled?.completion_rate ?? null;
    case 'matchScore':
      return matchScoreOf(r);
  }
}

function SortableTh({
  label,
  sortKey,
  current,
  dir,
  onSort,
  align = 'left',
  className = '',
}: {
  label: string;
  sortKey: SortKey;
  current: SortKey;
  dir: SortDir;
  onSort: (key: SortKey) => void;
  align?: 'left' | 'right';
  className?: string;
}) {
  const active = current === sortKey;
  return (
    <th className={`px-4 py-3 font-semibold ${className}`}>
      <button
        type="button"
        onClick={() => onSort(sortKey)}
        className={`inline-flex items-center gap-1 uppercase tracking-wider transition-colors hover:text-foreground ${
          active ? 'text-foreground' : 'text-muted-foreground'
        } ${align === 'right' ? 'flex-row-reverse' : ''}`}
        title={`Sort by ${label} (${active && dir === 'desc' ? 'descending — click for ascending' : active ? 'ascending — click for descending' : 'click to sort'})`}
      >
        {label}
        {active ? (
          dir === 'desc' ? (
            <ArrowDown className="h-3 w-3" />
          ) : (
            <ArrowUp className="h-3 w-3" />
          )
        ) : (
          <ArrowUpDown className="h-3 w-3 opacity-40" />
        )}
      </button>
    </th>
  );
}

function EloCell({ row }: { row: BenchmarkRow }) {
  const e = row.elo;
  if (!e) return <span className="text-muted-foreground/60">—</span>;
  const main = e.elo != null ? String(Math.round(e.elo)) : (e.display ?? '—');
  return (
    <span className="whitespace-nowrap">
      <span className="font-semibold">{main}</span>
      {e.ciLow != null && e.ciHigh != null && (
        <span className="ml-1 text-xs text-muted-foreground">
          {Math.round(e.ciLow)}–{Math.round(e.ciHigh)}
        </span>
      )}
      {e.belowFloor && (
        <span className="ml-1 text-xs text-amber-500" title="Below the calibrated ladder floor">
          ▼
        </span>
      )}
      {e.aboveCeiling && (
        <span className="ml-1 text-xs text-amber-500" title="Above the calibrated ladder ceiling">
          ▲
        </span>
      )}
      {e.stale && (
        <span
          className="ml-1 text-xs text-amber-500"
          title="Measured under a previous play style — the shipped policy has changed since this rating was fitted"
        >
          older play style
        </span>
      )}
    </span>
  );
}

function BenchTable({ rows, policyNote }: { rows: BenchmarkRow[]; policyNote: string }) {
  const [sortKey, setSortKey] = useState<SortKey>('created');
  const [sortDir, setSortDir] = useState<SortDir>('desc');

  const onSort = (key: SortKey) => {
    if (key === sortKey) {
      setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortKey(key);
      setSortDir('desc');
    }
  };

  // Nulls always sink to the bottom regardless of direction.
  const sorted = [...rows].sort((a, b) => {
    const va = sortValue(a, sortKey);
    const vb = sortValue(b, sortKey);
    if (va == null && vb == null) return 0;
    if (va == null) return 1;
    if (vb == null) return -1;
    return sortDir === 'desc' ? vb - va : va - vb;
  });

  const sortProps = { current: sortKey, dir: sortDir, onSort };

  return (
    <div className="overflow-x-auto rounded-xl border border-border bg-card">
      <table className="w-full min-w-[1100px] border-collapse text-sm">
        <thead>
          <tr className="border-b border-border text-left text-xs uppercase tracking-wider text-muted-foreground">
            <th className="px-4 py-3 font-semibold">Checkpoint</th>
            <SortableTh label="Rated" sortKey="created" {...sortProps} />
            <SortableTh label="Elo (95% CI)" sortKey="elo" {...sortProps} />
            <th className="px-4 py-3 text-right font-semibold" colSpan={2}>
              Wide bench — greedy
            </th>
            <th className="px-4 py-3 text-right font-semibold" colSpan={2}>
              Wide bench — sampled
            </th>
            <SortableTh label="Match score" sortKey="matchScore" align="right" {...sortProps} />
            <th className="px-4 py-3 text-right font-semibold">Narrow bench</th>
          </tr>
          <tr className="border-b border-border text-right text-[0.7rem] normal-case tracking-normal text-muted-foreground/80">
            <th className="px-4 py-1.5" />
            <th className="px-4 py-1.5" />
            <th className="px-4 py-1.5 text-left">vs calibrated Stockfish</th>
            <th className="px-4 py-1.5">
              <button
                type="button"
                onClick={() => onSort('greedyComp')}
                className={`inline-flex items-center gap-0.5 transition-colors hover:text-foreground ${
                  sortKey === 'greedyComp' ? 'text-foreground' : ''
                }`}
              >
                comp.
                {sortKey === 'greedyComp' ? (
                  sortDir === 'desc' ? (
                    <ArrowDown className="h-3 w-3" />
                  ) : (
                    <ArrowUp className="h-3 w-3" />
                  )
                ) : (
                  <ArrowUpDown className="h-3 w-3 opacity-40" />
                )}
              </button>
            </th>
            <th className="px-4 py-1.5">frft ply</th>
            <th className="px-4 py-1.5">
              <button
                type="button"
                onClick={() => onSort('sampledComp')}
                className={`inline-flex items-center gap-0.5 transition-colors hover:text-foreground ${
                  sortKey === 'sampledComp' ? 'text-foreground' : ''
                }`}
              >
                comp.
                {sortKey === 'sampledComp' ? (
                  sortDir === 'desc' ? (
                    <ArrowDown className="h-3 w-3" />
                  ) : (
                    <ArrowUp className="h-3 w-3" />
                  )
                ) : (
                  <ArrowUpDown className="h-3 w-3 opacity-40" />
                )}
              </button>
            </th>
            <th className="px-4 py-1.5">frft ply</th>
            <th className="px-4 py-1.5">W+½D / games</th>
            <th className="px-4 py-1.5">greedy / sampled</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => {
            const wb = r.wideBench;
            const narrowG = r.narrow?.greedy;
            const narrowS = r.narrow?.sampled;
            return (
              <tr
                key={r.id}
                className={`border-b border-border/60 align-top last:border-0 hover:bg-accent/40 ${
                  r.isDefault ? 'bg-primary/5' : ''
                }`}
              >
                <td className="px-4 py-3">
                  <div className="font-medium leading-snug">
                    {r.label}
                    {r.isDefault && (
                      <span className="ml-2 rounded-full bg-primary px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wide text-primary-foreground">
                        shipped
                      </span>
                    )}
                    {r.archived && (
                      <span
                        className="ml-2 rounded-full bg-muted px-2 py-0.5 text-[0.65rem] font-semibold uppercase tracking-wide text-muted-foreground"
                        title={r.archivedReason ?? 'Retired checkpoint'}
                      >
                        archived
                      </span>
                    )}
                  </div>
                  <div className="mt-0.5 font-mono text-[0.7rem] text-muted-foreground">
                    {r.id}
                    {r.stage && <span className="ml-2 text-muted-foreground/70">· {r.stage}</span>}
                  </div>
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-muted-foreground">
                  {fmtDate(r.created)}
                </td>
                <td className="px-4 py-3">
                  <EloCell row={r} />
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-right font-medium">
                  {pct(wb?.greedy?.completion_rate)}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-right text-muted-foreground">
                  {num(wb?.greedy?.median_forfeit_ply)}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-right font-medium">
                  {pct(wb?.sampled?.completion_rate)}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-right text-muted-foreground">
                  {num(wb?.sampled?.median_forfeit_ply)}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-right">
                  {matchScoreOf(r) != null
                    ? [
                        r.matchScore,
                        ...(r.matchScore == null
                          ? [wb?.greedy?.match_score, wb?.sampled?.match_score]
                          : []),
                      ]
                        .filter((x): x is number => x != null)
                        .map((x) => x.toFixed(2))
                        .join(' / ')
                    : '—'}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-right text-muted-foreground">
                  {narrowG || narrowS
                    ? `${pct(narrowG?.completion_rate)} / ${pct(narrowS?.completion_rate)}`
                    : '—'}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="border-t border-border px-4 py-2.5 text-xs text-muted-foreground">{policyNote}</p>
    </div>
  );
}

export default function Benchmarks() {
  // Archived (retired) checkpoints are hidden by default; the toggle is
  // remembered per browser under the same key the play/arena pickers use.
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
  const archivedCount = benchmarks.rows.filter((r) => r.archived).length;
  const visible = benchmarks.rows.filter((r) => showArchived || !r.archived);
  const rawRows = visible.filter((r) => r.policyClass === 'raw move-generation');
  const harnessRows = visible.filter((r) => r.policyClass !== 'raw move-generation');

  return (
    <div className="min-h-screen bg-background">
      <SiteHeader />
      <div className="mx-auto max-w-[1400px] px-6 py-10">
        <header className="mb-8 max-w-3xl">
          <p className="mb-2 font-mono text-sm text-primary">The scoreboard</p>
          <h1 className="font-serif text-3xl font-semibold tracking-tight sm:text-4xl">
            Every benchmark, every checkpoint
          </h1>
          <p className="mt-4 leading-relaxed text-muted-foreground">
            The complete record of measured results across training generations —
            regenerated from the checkpoint registry on every build, so a new
            benchmark run appears here automatically. Wide-bench numbers are 50-game
            matches vs Stockfish skill 0 under each decoding policy; the Elo column
            fits the shipped policy against calibrated Stockfish rungs. See{' '}
            <Link
              href="/walkthrough/04-eval"
              className="text-primary underline-offset-2 hover:underline"
            >
              Chapter 4
            </Link>{' '}
            for what each metric means and when to distrust it. Click a column
            header to sort — newest first by default.
          </p>
          {archivedCount > 0 && (
            <label className="mt-4 flex w-fit cursor-pointer items-center gap-2 text-sm text-muted-foreground">
              <input
                type="checkbox"
                checked={showArchived}
                onChange={(e) => toggleShowArchived(e.target.checked)}
                data-testid="checkbox-show-archived"
                className="h-4 w-4 accent-primary"
              />
              Show archived checkpoints ({archivedCount} retired)
            </label>
          )}
        </header>

        <section className="mb-10">
          <h2 className="mb-3 text-lg font-semibold tracking-tight">
            Raw move-generation policy
          </h2>
          <p className="mb-4 max-w-3xl text-sm text-muted-foreground">
            Checkpoints that generate moves directly — the policy classes the
            walkthrough's headline metrics (completion rate, forfeit ply, Elo) are
            defined for.
          </p>
          <BenchTable
            rows={rawRows}
            policyNote="Completion = fraction of games reaching a legal conclusion; frft ply = median ply of the first illegal move (higher is better). Narrow bench = quick 8–20-game gate benches recorded at training time; wide-bench numbers supersede them."
          />
        </section>

        {harnessRows.length > 0 && (
          <section className="mb-10">
            <h2 className="mb-3 text-lg font-semibold tracking-tight">
              Harness-assisted policy classes
            </h2>
            <p className="mb-4 max-w-3xl text-sm text-muted-foreground">
              Value-argmax, pick-format, and dense-CoT checkpoints. Their completion
              is ~100% by construction (the harness guarantees a legal move), so
              their numbers are a separate policy class and are{' '}
              <strong className="text-foreground">not comparable</strong> to the raw
              completion rates above — match score is the meaningful metric here.
            </p>
            <BenchTable
              rows={harnessRows}
              policyNote="Harness-assisted policies complete games by construction; completion columns are omitted as meaningless for this class. Match score (wins + half-draws over games) vs Stockfish is the honest metric."
            />
          </section>
        )}

        <footer className="mt-12 border-t border-border pt-6 text-sm text-muted-foreground">
          Source: <code className="font-mono text-xs">chess-trainer/artifacts/checkpoints.json</code>{' '}
          — {benchmarks.rows.length} benchmarked checkpoints. The bench harnesses
          (wide_bench, elo_ladder, bench_ckpt) annotate the registry when they run;
          this page rebuilds from it automatically.
        </footer>
      </div>
    </div>
  );
}
