import { useState } from 'react';
import { ChessGame } from '@/components/ChessGame';
import { ArenaGame } from '@/components/ArenaGame';
import { LichessMonitor } from '@/components/LichessMonitor';
import { trackEvent } from '@/lib/analytics';

type Mode = 'play' | 'arena' | 'bot';

function initialMode(): Mode {
  try {
    const v = new URLSearchParams(window.location.search).get('view');
    if (v === 'arena') return 'arena';
    if (v === 'bot') return 'bot';
    return 'play';
  } catch {
    return 'play';
  }
}

function App() {
  const [mode, setMode] = useState<Mode>(initialMode);

  const tab = (m: Mode, label: string, testid: string) => (
    <button
      type="button"
      onClick={() => {
        if (mode === m) return;
        setMode(m);
        trackEvent('chess_mode_selected', { mode: m });
      }}
      className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
        mode === m
          ? 'bg-primary text-primary-foreground'
          : 'text-muted-foreground hover:text-foreground'
      }`}
      data-testid={testid}
    >
      {label}
    </button>
  );

  return (
    <div className="min-h-screen">
      <nav className="flex justify-center border-b border-border bg-card/60 px-4 py-2">
        <div className="flex gap-1 rounded-lg border border-border bg-background p-1">
          {tab('play', 'Play the engine', 'tab-play')}
          {tab('arena', 'Arena', 'tab-arena')}
          {tab('bot', 'Lichess Bot', 'tab-bot')}
        </div>
      </nav>
      {mode === 'play' ? <ChessGame /> : mode === 'arena' ? <ArenaGame /> : <LichessMonitor />}
    </div>
  );
}

export default App;
