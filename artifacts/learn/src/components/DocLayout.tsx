import { useState } from 'react';
import { SiteHeader } from '@/components/SiteHeader';
import { Sidebar } from '@/components/Sidebar';

/**
 * The shell for reading pages: sticky header, a persistent left sidebar on
 * desktop, and a slide-over sidebar on mobile. Children render in the main
 * reading column.
 */
export function DocLayout({
  activeKind,
  activeSlug,
  children,
}: {
  activeKind: 'chapter' | 'module';
  activeSlug: string;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);

  return (
    <div className="min-h-screen bg-background">
      <SiteHeader onToggleSidebar={() => setOpen((v) => !v)} />

      <div className="mx-auto flex max-w-[1400px] px-0 sm:px-6">
        {/* Desktop sidebar */}
        <aside className="sticky top-14 hidden h-[calc(100vh-3.5rem)] w-64 shrink-0 overflow-y-auto border-r border-border py-6 pl-1 pr-1 lg:block">
          <Sidebar activeKind={activeKind} activeSlug={activeSlug} />
        </aside>

        {/* Mobile slide-over */}
        {open && (
          <div className="fixed inset-0 z-50 lg:hidden">
            <div
              className="absolute inset-0 bg-black/40"
              onClick={() => setOpen(false)}
            />
            <aside className="absolute left-0 top-0 h-full w-72 overflow-y-auto border-r border-border bg-background px-3 py-6 shadow-xl">
              <div onClick={() => setOpen(false)}>
                <Sidebar activeKind={activeKind} activeSlug={activeSlug} />
              </div>
            </aside>
          </div>
        )}

        <main className="min-w-0 flex-1">{children}</main>
      </div>
    </div>
  );
}
