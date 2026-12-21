type AnalyticsData = Record<string, string | number | boolean>;

declare global {
  interface Window {
    umami?: {
      track(
        name: string,
        data?: AnalyticsData,
      ): void | PromiseLike<void>;
    };
  }
}

/**
 * Send a custom event when the optional Replit-injected tracker is available.
 * Analytics is deliberately best-effort: it must never affect the reading
 * experience, including when a tracker implementation returns a rejected
 * promise.
 */
export function trackEvent(
  name: string,
  data?: AnalyticsData,
): void {
  if (typeof window === 'undefined') return;

  try {
    const result = window.umami?.track(name, {
      ...data,
      app: 'learn',
    });
    void Promise.resolve(result).catch(() => {
      // Analytics must never break the app.
    });
  } catch {
    // Analytics must never break the app.
  }
}