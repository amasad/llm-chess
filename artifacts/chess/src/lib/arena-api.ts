// Client for the arena (anything vs. anything). Mirrors chess-api.ts: the
// Python service owns the rules and all players; the browser drives the game
// loop by POSTing the full history plus both participant specs and receiving
// one new ply at a time (stateless, so pause/refresh can never desync a game).

export type ArenaStatus = 'playing' | 'draw' | 'over';
export type ParticipantType = 'engine' | 'gpt' | 'claude' | 'stockfish';
export type Side = 'white' | 'black';

/** One side of an arena game: our engine at a checkpoint, a GPT or Claude
 *  model, or Stockfish at a preset level. Only the field matching `type` is
 *  used. */
export interface Participant {
  type: ParticipantType;
  checkpointId?: string | null;
  model?: string | null;
  level?: string | null;
  /** Reasoning-effort override for GPT and OpenRouter-served Claude models
   * (sent only to models/providers that accept it). */
  reasoningEffort?: string | null;
}

/** Measured GPT Elo (from the gpt_elo ladder A/B), per model. */
export interface GptEloLabel {
  display: string | null;
  elo: number | null;
  ciLow: number | null;
  ciHigh: number | null;
  harness: string | null;
  measuredAt: string | null;
}

export interface StockfishLevel {
  id: string;
  label: string;
  /** Ladder-calibrated where measured (`eloCalibrated`), rough estimate otherwise. */
  elo: number;
  eloCalibrated: boolean;
}

export interface ArenaConfig {
  /** Legacy alias of gptAvailable (engine/Stockfish sides always work). */
  available: boolean;
  gptAvailable: boolean;
  models: string[];
  defaultModel: string;
  /** Claude runs on Replit's AI gateway — available without a personal key. */
  claudeAvailable?: boolean;
  claudeModels?: string[];
  defaultClaudeModel?: string;
  claudeError?: string | null;
  /** Newer Claude generations (Opus 5, Fable 5) are served via OpenRouter;
   * provider-qualified model ids (`anthropic/...`) route there. */
  openrouterAvailable?: boolean;
  openrouterClaudeModels?: string[];
  openrouterError?: string | null;
  stockfishLevels: StockfishLevel[];
  defaultStockfishLevel: string;
  attemptsPerMove: number;
  defaultMaxPlies: number;
  /** GPT harness in effect ("improved" chains reasoning across moves). */
  harness?: string;
  reasoningEffort?: string | null;
  /** Ladder-measured Elo per GPT model (never a guess). */
  gptElo?: Record<string, GptEloLabel>;
  error: string | null;
}

export interface ArenaMove {
  side: Side;
  participant: ParticipantType;
  uci: string;
  san: string;
  /** "vote"/"model" = the player produced it; "fallback" = random legal rescue. */
  source: 'vote' | 'model' | 'fallback';
  attempts: number;
  detail: string | null;
  /** Checkpoint id, GPT/Claude model name, or Stockfish level id of the mover. */
  model: string | null;
  thinkingMs: number;
  /** Chat models only: the move continued the model's own thread. */
  chained?: boolean;
}

export interface ArenaState {
  fen: string;
  history: string[];
  turn: Side;
  participants: { white: Participant; black: Participant };
  status: ArenaStatus;
  result: string | null;
  resultReason: string | null;
  winner: Side | null;
  lastMove: { from: string; to: string } | null;
  check: boolean;
  move?: ArenaMove;
}

export interface ArenaStepRequest {
  history: string[];
  white: Participant;
  black: Participant;
  maxPlies?: number;
}

const BASE = import.meta.env.BASE_URL; // ends with "/"

export async function getArenaConfig(): Promise<ArenaConfig> {
  const res = await fetch(`${BASE}engine/arena/config`);
  if (!res.ok) throw new Error(res.statusText);
  return res.json() as Promise<ArenaConfig>;
}

export async function arenaStep(req: ArenaStepRequest): Promise<ArenaState> {
  const res = await fetch(`${BASE}engine/arena/step`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = data.detail ?? detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<ArenaState>;
}
