import { trackEvent } from './analytics.ts';
import type { Color, GameState } from './chess-api';

/**
 * One observer per game. Only authoritative responses reach this function:
 * empty board views, optimistic moves, aborted requests and retries aren't starts.
 * The caller replaces this observer when resetting the game.
 */
export function createGameAnalytics(humanColor: Color) {
  let started = false;
  let completed = false;
  return (state: Pick<GameState, 'history' | 'status' | 'result'>): void => {
    if (completed || (!state.history.length && state.status === 'playing')) return;
    if (!started) {
      started = true;
      trackEvent('game_started', { human_color: humanColor });
    }
    if (state.status === 'playing') return;
    completed = true;
    const humanWin = humanColor === 'white' ? '1-0' : '0-1';
    const humanLoss = humanColor === 'white' ? '0-1' : '1-0';
    const result = state.result === humanWin ? 'won'
      : state.result === humanLoss ? 'lost'
      : state.result === '1/2-1/2' ? 'draw' : 'other';
    trackEvent('game_completed', {
      human_color: humanColor,
      result,
      status: state.status,
      plies: state.history.length,
    });
  };
}