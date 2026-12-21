import { Link } from 'wouter';
import { Compass } from 'lucide-react';

export default function NotFound() {
  return (
    <div className="flex min-h-[70vh] w-full items-center justify-center bg-background px-6">
      <div className="max-w-md text-center">
        <Compass className="mx-auto h-10 w-10 text-primary" />
        <h1 className="mt-4 font-serif text-3xl font-semibold tracking-tight">
          Off the board
        </h1>
        <p className="mt-3 text-muted-foreground">
          That page isn't part of the walkthrough. Head back to the start and
          pick up the story.
        </p>
        <Link
          href="/"
          className="hover-elevate mt-6 inline-flex items-center rounded-lg bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground"
        >
          Back to the overview
        </Link>
      </div>
    </div>
  );
}
