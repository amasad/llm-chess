type AnalyticsData = Record<string, string | number | boolean>;

declare global {
  interface Window {
    umami?: {
      track(name: string, data?: AnalyticsData): void | Promise<unknown>;
    };
  }
}

/** The publishing proxy supplies Umami. Never let tracking interrupt play. */
export function trackEvent(name: string, data?: AnalyticsData): void {
  if (typeof window === 'undefined') return;
  try {
    const pending = window.umami?.track(name, { ...data, app: 'chess' });
    if (pending) void Promise.resolve(pending).catch(() => {});
  } catch {
    // Tracking is optional, including when the injected script is unavailable.
  }
}