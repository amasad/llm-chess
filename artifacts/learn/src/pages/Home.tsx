import { Link } from 'wouter';
import { ArrowRight, BookOpen, Code2 } from 'lucide-react';
import { SiteHeader } from '@/components/SiteHeader';
import { trackEvent } from '@/lib/analytics';
import { chapters, modules, getModule } from '@/lib/content';

const handle = import.meta.env.VITE_LICHESS_USERNAME?.trim();
const lichessUrl = handle ? `https://lichess.org/@/${encodeURIComponent(handle)}` : null;

export default function Home() {
  const overview = chapters[0];

  return (
    <div className="min-h-screen bg-background">
      <SiteHeader />

      {/* Hero */}
      <section className="border-b border-border">
        <div className="mx-auto max-w-3xl px-6 py-16 sm:py-24">
          <p className="mb-4 font-mono text-sm text-primary">
            A literate-programming walkthrough
          </p>
          <h1 className="font-serif text-4xl font-semibold leading-tight tracking-tight sm:text-5xl">
            How to teach a language model to play chess
          </h1>
          <p className="mt-6 text-lg leading-relaxed text-muted-foreground">
            General chat models are famously bad at chess — they play illegal
            moves and lose track of the board. This is the annotated story of
            turning a general LLM into a chess engine that plays legal, sensible
            moves: representation, data, supervised fine-tuning, reinforcement
            learning, evaluation, and play. Read the story, then drop straight
            into the exact code that implements each idea.
          </p>
          <div className="mt-9 flex flex-wrap gap-3">
            <Link
              href={`/walkthrough/${overview.slug}`}
              className="hover-elevate inline-flex items-center gap-2 rounded-lg bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground shadow-sm"
            >
              Start reading <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              href="/code/config"
              className="hover-elevate inline-flex items-center gap-2 rounded-lg border border-border bg-card px-5 py-2.5 text-sm font-medium"
            >
              <Code2 className="h-4 w-4" /> Browse the source
            </Link>
          </div>
        </div>
      </section>

      <div className="mx-auto grid max-w-6xl gap-12 px-6 py-16 lg:grid-cols-[1.4fr_1fr]">
        {/* Walkthrough chapters */}
        <section>
          <div className="mb-6 flex items-center gap-2">
            <BookOpen className="h-5 w-5 text-primary" />
            <h2 className="text-xl font-semibold tracking-tight">
              The walkthrough
            </h2>
          </div>
          <ol className="space-y-3">
            {chapters.map((c, i) => (
              <li key={c.slug}>
                <Link
                  href={`/walkthrough/${c.slug}`}
                  className="hover-elevate group block rounded-xl border border-border bg-card p-4"
                >
                  <div className="flex items-baseline gap-3">
                    <span className="font-mono text-sm text-muted-foreground">
                      {String(i).padStart(2, '0')}
                    </span>
                    <div className="min-w-0">
                      <h3 className="font-medium leading-snug tracking-tight group-hover:text-primary">
                        {c.title.replace(/^Chapter\s+\d+\s*[—-]\s*/i, '')}
                      </h3>
                      {c.blurb && (
                        <p className="mt-1 line-clamp-2 text-sm text-muted-foreground">
                          {c.blurb}
                        </p>
                      )}
                    </div>
                  </div>
                </Link>
              </li>
            ))}
          </ol>
        </section>

        {/* Module reference */}
        <section>
          <div className="mb-6 flex items-center gap-2">
            <Code2 className="h-5 w-5 text-primary" />
            <h2 className="text-xl font-semibold tracking-tight">
              Annotated source
            </h2>
          </div>
          <ul className="space-y-1.5">
            {modules.map((m) => (
              <li key={m.slug}>
                <Link
                  href={`/code/${m.slug}`}
                  className="hover-elevate group flex items-center justify-between rounded-lg border border-transparent px-3 py-2 hover:border-border"
                >
                  <div className="min-w-0">
                    <p className="font-mono text-sm group-hover:text-primary">
                      {m.filename}
                    </p>
                    <p className="truncate text-xs text-muted-foreground">
                      {m.blurb}
                    </p>
                  </div>
                  <span className="ml-3 shrink-0 font-mono text-[0.7rem] text-muted-foreground/60">
                    {m.lineCount}
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      </div>

      <footer className="border-t border-border">
        <div className="mx-auto max-w-6xl px-6 py-8 text-sm text-muted-foreground">
          Generated from the{' '}
          <code className="font-mono text-xs">chess-trainer</code> source —
          {modules.length} modules, {chapters.length} chapters. Every page is
          built from the docs and code, so it stays in sync with the project.
          {lichessUrl && <>The trained engine also plays real people as a{' '}
          <a
            href={lichessUrl}
            target="_blank"
            rel="noreferrer"
            onClick={() =>
              trackEvent('play_cta_clicked', {
                destination: 'lichess',
                location: 'home_footer',
              })
            }
            className="underline decoration-dotted underline-offset-2 hover:text-primary"
            data-testid="link-lichess-bot"
          >
            bot on Lichess
          </a>.
          </>}
        </div>
      </footer>
    </div>
  );
}
