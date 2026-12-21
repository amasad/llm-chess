import { Link, useLocation } from 'wouter';
import { Moon, Sun, Menu } from 'lucide-react';
import { useTheme } from '@/lib/theme';

function NavLink({
  href,
  label,
  active,
}: {
  href: string;
  label: string;
  active: boolean;
}) {
  return (
    <Link
      href={href}
      className={`text-sm font-medium transition-colors hover:text-foreground ${
        active ? 'text-foreground' : 'text-muted-foreground'
      }`}
    >
      {label}
    </Link>
  );
}

export function SiteHeader({ onToggleSidebar }: { onToggleSidebar?: () => void }) {
  const { theme, toggle } = useTheme();
  const [location] = useLocation();

  return (
    <header className="sticky top-0 z-40 w-full border-b border-border bg-background/85 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-[1400px] items-center gap-4 px-4 sm:px-6">
        {onToggleSidebar && (
          <button
            type="button"
            aria-label="Toggle navigation"
            onClick={onToggleSidebar}
            className="hover-elevate -ml-1 rounded-md p-2 text-muted-foreground lg:hidden"
          >
            <Menu className="h-5 w-5" />
          </button>
        )}

        <Link href="/" className="flex items-center gap-2.5">
          <span className="grid h-8 w-8 place-items-center rounded-md bg-primary text-primary-foreground shadow-sm">
            <span className="text-lg leading-none">♞</span>
          </span>
          <span className="hidden font-semibold tracking-tight sm:inline">
            Teaching an LLM Chess
          </span>
        </Link>

        <nav className="ml-auto flex items-center gap-5">
          <NavLink
            href="/walkthrough/00-overview"
            label="Walkthrough"
            active={location.startsWith('/walkthrough')}
          />
          <NavLink
            href="/code/config"
            label="Annotated code"
            active={location.startsWith('/code')}
          />
          <NavLink
            href="/benchmarks"
            label="Benchmarks"
            active={location.startsWith('/benchmarks')}
          />
          <button
            type="button"
            aria-label="Toggle theme"
            onClick={toggle}
            className="hover-elevate rounded-md p-2 text-muted-foreground"
          >
            {theme === 'dark' ? (
              <Sun className="h-4.5 w-4.5" />
            ) : (
              <Moon className="h-4.5 w-4.5" />
            )}
          </button>
        </nav>
      </div>
    </header>
  );
}
