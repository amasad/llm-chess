# Appendix D — Building the website: docs that live next to the code

> Code: [`artifacts/learn/`](../../artifacts/learn/),
> [`artifacts/learn/scripts/content-gen.mjs`](../../artifacts/learn/scripts/content-gen.mjs)

The walkthrough you are reading is part of the same repository as the training
code. That proximity is intentional: when the code changes, the docs update too,
and there is only one copy of each explanation.

## The structure

The site is a React app served by Vite. Its content lives in two places:

- **`chess-trainer/docs/*.md`** — the Markdown source for every chapter, including
  this one. These are the files an author edits.
- **`artifacts/learn/src/generated/content.ts`** — a generated TypeScript module
  that the app actually imports. It embeds the Markdown and registers the chapter
  metadata, so the rest of the app never reads the filesystem at runtime.

A generator script bridges the two:

```
chess-trainer/docs/*.md
        │
        ▼
artifacts/learn/scripts/content-gen.mjs     ← the bridge
        │
        ▼
artifacts/learn/src/generated/content.ts    ← what the app imports
```

After any change to a `.md` file, re-run the generator:

```bash
node artifacts/learn/scripts/content-gen.mjs
```

and commit the regenerated `content.ts` alongside the Markdown. The app then
reflects the change on the next hot-reload (or restart).

## The annotated-code pages

The walkthrough also has pages that render the Python source files directly —
not screenshots, not copy-pasted snippets, but the *live* `.py` files with
section-level anchors so chapters can deep-link to specific functions.

The generator reads `chess_trainer/__init__.py` to discover which Python modules
to render. Modules listed there, in order, become the module pages under `/code`.
Within each file the generator looks for the **first top-level `def` or `class`
after a `## Section` heading** to create the anchor.

Two things follow from that:

1. **Link targets are the first symbol in a section.** If you add a deep-link from
   a chapter, make sure you're pointing at the first definition after the relevant
   heading — e.g. `../chess_trainer/rl_env.py#compute_reward` works because
   `compute_reward` is the first function after its section heading.
2. **Modules must be in `__init__.py` to be routable.** A module that isn't listed
   there simply isn't reachable from `/code`.

## How the sidebar groups chapters

The sidebar reads each chapter's **slug prefix** to decide which section label to
show:

| slug range | section header |
|---|---|
| `00-` through `04-` | Foundations |
| `05-` through `11-` | Main Thread |
| `appendix-*` | Appendix |

This mapping lives entirely in `Sidebar.tsx` — the Markdown files themselves carry
no metadata for it. Adding a new Foundations chapter means giving it a `0x-` slug;
an experiment chapter that doesn't fit the main story belongs in `appendix-*`.

## Why this appendix exists

Documentation that lives *in a separate wiki* or *in a README* gradually diverges
from the real code: the code changes for reasons the doc author doesn't know about,
and the doc isn't in the diff. Documentation that is generated *from* the code
can't diverge — but it can only say what the code already expresses. The walkthrough
is a middle path: prose that explains *why* lives in these `.md` files (where
humans author it), and prose that explains *what* is generated directly from the
`.py` files. Both live in the same repository, both are versioned in the same
commit, and both are reviewed together.

The one discipline that makes the whole thing work: **run the generator before you
commit**, and commit both files together. A Markdown edit without a corresponding
`content.ts` regeneration produces a stale site; the easiest way to notice is to
just look at the running app before committing.

Return to [Chapter 0 — Overview](00-overview.md).
