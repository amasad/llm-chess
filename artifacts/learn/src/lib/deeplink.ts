// Shared hand-off for in-page anchor scrolling across SPA navigations.
//
// When a link points at a specific symbol (e.g. `/code/chess_core#parse_model_move`),
// SpaHtml stashes the desired element id here before navigating. The destination
// page consumes it once it mounts and scrolls the matching annotated-source
// segment into view. Kept in a module singleton so it survives the (synchronous)
// route swap without threading state through the router.

let pending: string | null = null;

export function setPendingAnchor(id: string): void {
  pending = id;
}

export function consumePendingAnchor(): string | null {
  const id = pending;
  pending = null;
  return id;
}

export function scrollToAnchor(id: string): boolean {
  const el = document.getElementById(id);
  if (el) {
    el.scrollIntoView({ block: 'start' });
    return true;
  }
  return false;
}
