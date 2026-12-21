import { content, type Chapter, type CodeModule, type BenchmarkRow } from '@/generated/content';

export { content };
export type { Chapter, CodeModule, BenchmarkRow };

export const chapters = content.chapters;
export const modules = content.modules;
export const benchmarks = content.benchmarks;

export function getChapter(slug: string): Chapter | undefined {
  return chapters.find((c) => c.slug === slug);
}

export function getModule(slug: string): CodeModule | undefined {
  return modules.find((m) => m.slug === slug);
}

export function chapterNeighbors(slug: string): {
  prev?: Chapter;
  next?: Chapter;
} {
  const i = chapters.findIndex((c) => c.slug === slug);
  return {
    prev: i > 0 ? chapters[i - 1] : undefined,
    next: i >= 0 && i < chapters.length - 1 ? chapters[i + 1] : undefined,
  };
}

export function moduleNeighbors(slug: string): {
  prev?: CodeModule;
  next?: CodeModule;
} {
  const i = modules.findIndex((m) => m.slug === slug);
  return {
    prev: i > 0 ? modules[i - 1] : undefined,
    next: i >= 0 && i < modules.length - 1 ? modules[i + 1] : undefined,
  };
}

/** Modules a chapter is "about" that actually have annotated pages. */
export function chapterModules(chapter: Chapter): CodeModule[] {
  return chapter.moduleSlugs
    .map((s) => getModule(s))
    .filter((m): m is CodeModule => Boolean(m));
}

/** Strip "Chapter N — " from a chapter title, for compact nav labels. */
export function shortChapterTitle(title: string): string {
  return title.replace(/^Chapter\s+\d+\s*[—-]\s*/i, '');
}
