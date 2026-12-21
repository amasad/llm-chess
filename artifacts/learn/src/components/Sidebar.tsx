import { Link } from 'wouter';
import { chapters, modules } from '@/lib/content';

function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <p className="px-3 pb-1.5 pt-5 text-xs font-semibold uppercase tracking-wider text-muted-foreground first:pt-0">
      {children}
    </p>
  );
}

function Row({
  href,
  active,
  index,
  title,
  subtitle,
}: {
  href: string;
  active: boolean;
  index: string;
  title: string;
  subtitle?: string;
}) {
  return (
    <Link
      href={href}
      className={`hover-elevate group flex items-baseline gap-2.5 rounded-md px-3 py-1.5 ${
        active ? 'bg-accent text-accent-foreground' : 'text-muted-foreground'
      }`}
    >
      <span
        className={`w-5 shrink-0 font-mono text-xs ${
          active ? 'text-primary' : 'text-muted-foreground/70'
        }`}
      >
        {index}
      </span>
      <span className="min-w-0">
        <span
          className={`block truncate text-sm leading-tight ${
            active ? 'font-medium text-foreground' : 'group-hover:text-foreground'
          }`}
        >
          {title}
        </span>
        {subtitle && (
          <span className="block truncate font-mono text-[0.7rem] text-muted-foreground/70">
            {subtitle}
          </span>
        )}
      </span>
    </Link>
  );
}

/** Determine which sidebar section a chapter slug belongs to. */
function getSection(slug: string): 'foundations' | 'main' | 'appendix' {
  if (slug.startsWith('appendix-')) return 'appendix';
  const n = parseInt(slug.slice(0, 2), 10);
  if (n <= 4) return 'foundations';
  return 'main';
}

export function Sidebar({
  activeKind,
  activeSlug,
}: {
  activeKind: 'chapter' | 'module';
  activeSlug: string;
}) {
  const foundations = chapters.filter((c) => getSection(c.slug) === 'foundations');
  const mainThread = chapters.filter((c) => getSection(c.slug) === 'main');
  const appendix = chapters.filter((c) => getSection(c.slug) === 'appendix');

  const renderChapter = (c: (typeof chapters)[number]) => (
    <Row
      key={c.slug}
      href={`/walkthrough/${c.slug}`}
      active={activeKind === 'chapter' && activeSlug === c.slug}
      index={c.number}
      title={c.title.replace(/^(Chapter\s+\d+|Appendix\s+[A-Z])\s*[—–-]\s*/i, '')}
    />
  );

  return (
    <nav className="pb-16 pr-2">
      <SectionLabel>Foundations</SectionLabel>
      <div className="space-y-0.5">{foundations.map(renderChapter)}</div>

      <SectionLabel>Main Thread</SectionLabel>
      <div className="space-y-0.5">{mainThread.map(renderChapter)}</div>

      <SectionLabel>Appendix</SectionLabel>
      <div className="space-y-0.5">{appendix.map(renderChapter)}</div>

      <SectionLabel>Annotated source</SectionLabel>
      <div className="space-y-0.5">
        {modules.map((m, i) => (
          <Row
            key={m.slug}
            href={`/code/${m.slug}`}
            active={activeKind === 'module' && activeSlug === m.slug}
            index={String(i + 1)}
            title={m.slug}
            subtitle={`${m.filename} · ${m.lineCount} lines`}
          />
        ))}
      </div>
    </nav>
  );
}
