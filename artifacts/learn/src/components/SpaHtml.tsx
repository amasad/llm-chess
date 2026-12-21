import { useCallback } from 'react';
import { useLocation } from 'wouter';
import { setPendingAnchor, scrollToAnchor } from '@/lib/deeplink';

/**
 * Renders generated HTML (chapters, module intros, annotated prose) and turns
 * in-site links into single-page navigations. The content generator tags any
 * cross-reference with `data-spa="/route"`; here we intercept clicks on those
 * and route through wouter instead of doing a full page reload.
 *
 * A route may carry a `#symbol` anchor (deep link to a specific function/class in
 * the annotated source). We split it off, navigate to the page, and scroll the
 * target segment into view — either right now (same page) or after the
 * destination page mounts and consumes the pending anchor.
 */
export function SpaHtml({
  html,
  className,
}: {
  html: string;
  className?: string;
}) {
  const [, setLocation] = useLocation();

  const onClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      const target = (e.target as HTMLElement).closest('a[data-spa]');
      if (!target) return;
      const route = target.getAttribute('data-spa');
      if (!route) return;
      e.preventDefault();

      const hashIndex = route.indexOf('#');
      const path = hashIndex >= 0 ? route.slice(0, hashIndex) : route;
      const hash = hashIndex >= 0 ? route.slice(hashIndex + 1) : '';

      if (hash) {
        setPendingAnchor(hash);
        setLocation(path);
        // Same-page navigations: the target already exists, so scroll once the
        // browser has painted. Cross-page ones are handled by the destination.
        requestAnimationFrame(() => scrollToAnchor(hash));
      } else {
        setLocation(path);
        window.scrollTo({ top: 0 });
      }
    },
    [setLocation],
  );

  return (
    <div
      className={className}
      onClick={onClick}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
