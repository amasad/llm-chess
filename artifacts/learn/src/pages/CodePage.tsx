import { useEffect } from 'react';
import { Link, useRoute } from 'wouter';
import { ArrowLeft, ArrowRight, BookOpen } from 'lucide-react';
import { DocLayout } from '@/components/DocLayout';
import { SpaHtml } from '@/components/SpaHtml';
import { trackEvent } from '@/lib/analytics';
import { consumePendingAnchor, scrollToAnchor } from '@/lib/deeplink';
import NotFound from '@/pages/not-found';
import {
  getModule,
  getChapter,
  moduleNeighbors,
  shortChapterTitle,
} from '@/lib/content';

export default function CodePage() {
  const [, params] = useRoute('/code/:slug');
  const slug = params?.slug ?? '';
  const mod = getModule(slug);

  // Scroll to a deep-linked symbol (from a prose link or a direct URL hash).
  useEffect(() => {
    const hash = consumePendingAnchor() ?? window.location.hash.slice(1);
    if (hash) requestAnimationFrame(() => scrollToAnchor(hash));
  }, [slug]);

  if (!mod) return <NotFound />;

  const { prev, next } = moduleNeighbors(slug);
  const chapter = mod.chapterSlug ? getChapter(mod.chapterSlug) : undefined;

  return (
    <DocLayout activeKind="module" activeSlug={slug}>
      <div className="px-0 py-8 lg:px-6 lg:py-10">
        {/* Header */}
        <div className="mx-auto max-w-5xl px-5 sm:px-2">
          <p className="mb-2 font-mono text-sm text-primary">
            Annotated source · {mod.path}
          </p>
          <h1 className="font-serif text-3xl font-semibold leading-tight tracking-tight">
            {mod.title}
          </h1>
          <p className="mt-2 text-muted-foreground">{mod.blurb}</p>

          {chapter ? (
            <Link
              href={`/walkthrough/${chapter.slug}`}
              className="hover-elevate mt-5 inline-flex items-center gap-2 rounded-lg border border-border bg-card px-3 py-1.5 text-sm"
            >
              <BookOpen className="h-4 w-4 text-primary" />
              Read the story:{' '}
              <span className="font-medium">
                {shortChapterTitle(chapter.title)}
              </span>
            </Link>
          ) : (
            <p className="mt-5 inline-flex items-center gap-2 rounded-lg border border-dashed border-border px-3 py-1.5 text-sm text-muted-foreground">
              <BookOpen className="h-4 w-4" />
              Foundational module — referenced throughout the walkthrough.
            </p>
          )}

          {/* Module intro (rendered docstring) */}
          {mod.introHtml && (
            <SpaHtml
              html={mod.introHtml}
              className="reading mt-8 border-b border-border pb-8"
            />
          )}
        </div>

        {/* Pycco-style two-column annotated body */}
        <div className="mx-auto mt-8 max-w-5xl overflow-hidden border-y border-border bg-card sm:rounded-xl sm:border">
          {mod.segments.map((seg, i) => (
            <div className="annotated-row" key={i} id={seg.anchor}>
              <div className="annotated-docs">
                {seg.docsHtml ? (
                  <SpaHtml html={seg.docsHtml} />
                ) : (
                  <span className="select-none font-mono text-xs text-muted-foreground/40">
                    ·
                  </span>
                )}
              </div>
              <div className={`annotated-code${seg.codeHtml ? '' : ' is-empty'}`}>
                {seg.codeHtml && (
                  <pre>
                    <code
                      className="hljs language-python"
                      dangerouslySetInnerHTML={{ __html: seg.codeHtml }}
                    />
                  </pre>
                )}
              </div>
            </div>
          ))}
        </div>

        {/* Prev / next modules */}
        <nav className="mx-auto mt-12 grid max-w-5xl gap-3 px-5 sm:grid-cols-2 sm:px-2">
          {prev ? (
            <Link
              href={`/code/${prev.slug}`}
              onClick={() =>
                trackEvent('source_navigation', {
                  action: 'previous',
                  from: 'source',
                  source_module: prev.slug,
                })
              }
              className="hover-elevate group rounded-xl border border-border bg-card p-4"
            >
              <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                <ArrowLeft className="h-3.5 w-3.5" /> Previous module
              </span>
              <span className="mt-1 block font-mono text-sm group-hover:text-primary">
                {prev.filename}
              </span>
            </Link>
          ) : (
            <span />
          )}
          {next && (
            <Link
              href={`/code/${next.slug}`}
              onClick={() =>
                trackEvent('source_navigation', {
                  action: 'next',
                  from: 'source',
                  source_module: next.slug,
                })
              }
              className="hover-elevate group rounded-xl border border-border bg-card p-4 text-right sm:col-start-2"
            >
              <span className="flex items-center justify-end gap-1.5 text-xs font-medium text-muted-foreground">
                Next module <ArrowRight className="h-3.5 w-3.5" />
              </span>
              <span className="mt-1 block font-mono text-sm group-hover:text-primary">
                {next.filename}
              </span>
            </Link>
          )}
        </nav>
      </div>
    </DocLayout>
  );
}
