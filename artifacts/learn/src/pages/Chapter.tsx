import { Link, useRoute } from 'wouter';
import { ArrowLeft, ArrowRight, Code2 } from 'lucide-react';
import { DocLayout } from '@/components/DocLayout';
import { SpaHtml } from '@/components/SpaHtml';
import { trackEvent } from '@/lib/analytics';
import NotFound from '@/pages/not-found';
import {
  getChapter,
  chapterNeighbors,
  chapterModules,
  shortChapterTitle,
} from '@/lib/content';

export default function Chapter() {
  const [, params] = useRoute('/walkthrough/:slug');
  const slug = params?.slug ?? '';
  const chapter = getChapter(slug);

  if (!chapter) return <NotFound />;

  const { prev, next } = chapterNeighbors(slug);
  const mods = chapterModules(chapter);

  return (
    <DocLayout activeKind="chapter" activeSlug={slug}>
      <div className="mx-auto max-w-3xl px-5 py-10 sm:px-8 lg:py-14">
        <p className="mb-2 font-mono text-sm text-primary">
          Chapter {chapter.number} · Walkthrough
        </p>
        <h1 className="font-serif text-3xl font-semibold leading-tight tracking-tight sm:text-[2.5rem]">
          {shortChapterTitle(chapter.title)}
        </h1>

        {/* Annotated-code links for this chapter */}
        {mods.length > 0 && (
          <div className="mt-6 rounded-xl border border-border bg-card p-4">
            <p className="mb-2.5 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              <Code2 className="h-4 w-4" /> Read the annotated code
            </p>
            <div className="flex flex-wrap gap-2">
              {mods.map((m) => (
                <Link
                  key={m.slug}
                  href={`/code/${m.slug}`}
                  onClick={() =>
                    trackEvent('source_navigation', {
                      action: 'open',
                      from: 'chapter',
                      source_module: m.slug,
                    })
                  }
                  className="hover-elevate inline-flex items-center gap-1.5 rounded-lg border border-border bg-background px-3 py-1.5 font-mono text-sm"
                >
                  {m.filename}
                  <ArrowRight className="h-3.5 w-3.5 text-muted-foreground" />
                </Link>
              ))}
            </div>
          </div>
        )}

        <SpaHtml html={chapter.html} className="reading mt-10" />

        {/* Prev / next */}
        <nav className="mt-16 grid gap-3 border-t border-border pt-8 sm:grid-cols-2">
          {prev ? (
            <Link
              href={`/walkthrough/${prev.slug}`}
              onClick={() =>
                trackEvent('chapter_navigation', {
                  direction: 'previous',
                  from_chapter: chapter.slug,
                  to_chapter: prev.slug,
                })
              }
              className="hover-elevate group rounded-xl border border-border bg-card p-4"
            >
              <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                <ArrowLeft className="h-3.5 w-3.5" /> Previous
              </span>
              <span className="mt-1 block font-medium group-hover:text-primary">
                {shortChapterTitle(prev.title)}
              </span>
            </Link>
          ) : (
            <span />
          )}
          {next && (
            <Link
              href={`/walkthrough/${next.slug}`}
              onClick={() =>
                trackEvent('chapter_navigation', {
                  direction: 'next',
                  from_chapter: chapter.slug,
                  to_chapter: next.slug,
                })
              }
              className="hover-elevate group rounded-xl border border-border bg-card p-4 text-right sm:col-start-2"
            >
              <span className="flex items-center justify-end gap-1.5 text-xs font-medium text-muted-foreground">
                Next <ArrowRight className="h-3.5 w-3.5" />
              </span>
              <span className="mt-1 block font-medium group-hover:text-primary">
                {shortChapterTitle(next.title)}
              </span>
            </Link>
          )}
        </nav>
      </div>
    </DocLayout>
  );
}
