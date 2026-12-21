"""Our action-value chess transformer: the model the plateau mission trains.

Chapter note
------------
The incumbent Qwen engine was trained by *behaviour cloning*: given a
position, imitate the move Stockfish chose. ChessBench (Ruoss et al., 2024)
showed that a different target trains a much stronger player at equal data:
**action values**. Given a position *and one candidate move*, the model
predicts the probability of winning after that move. At play time we score
every legal move and pick the best one. No search is involved, and each
legal move costs one forward pass in a batch.

This file is ours. It is not DeepMind's transformer. Only the data contract
(the FEN text and move vocabulary that their published labels use) is shared,
because we train on their labels. Everything else here is our own design:

* **Input.** 77 board tokens plus 1 move token. The board tokens use the
  side to move, the 64 squares, castling rights, the en-passant square and
  both clocks, read character by character. A **separate embedding table**
  for the move token keeps board characters and move ids from sharing rows.
* **Body.** A pre-LayerNorm transformer encoder with bidirectional attention.
  Every square can see every other square.
* **Head.** The move token's final state is mapped to 128 logits over win
  probability buckets (the "return buckets").
* **Target.** The label is a *Gaussian-smeared histogram* (HL-Gauss,
  Farebrother et al. 2024, "Stop Regressing"), not a one-hot bucket. Nearby
  buckets get partial credit, so the model learns that 0.61 and 0.62 are
  almost the same answer. That paper reports a consistent gain over one-hot
  classification for value learning.

Inference reads out the *expected* win probability, the sum of bucket
centre × bucket probability, for every legal move.
"""
from __future__ import annotations

import dataclasses

import numpy as np

# ---------------------------------------------------------------------------
# Data contract (shared with the published labels)

BOARD_CHARS = "0123456789abcdefghpnrkqPBNRQKw."
BOARD_LEN = 77
SEQ_LEN = BOARD_LEN + 1
NUM_BUCKETS = 128
BUCKET_CENTRES = (np.arange(NUM_BUCKETS, dtype=np.float32) + 0.5) / NUM_BUCKETS

_CHAR_LUT = np.full(256, 255, dtype=np.uint8)
for _i, _c in enumerate(BOARD_CHARS):
    _CHAR_LUT[ord(_c)] = _i


def _move_vocabulary() -> dict[str, int]:
    """All 1,968 from-to(+promotion) strings in the labels' id order."""
    import chess

    moves = []
    board = chess.BaseBoard.empty()
    for square in range(64):
        targets = []
        for piece in ("Q", "N"):
            board.set_piece_at(square, chess.Piece.from_symbol(piece))
            targets.extend(board.attacks(square))
        board.remove_piece_at(square)
        moves.extend(chess.square_name(square) + chess.square_name(t) for t in targets)
    for rank, next_rank in (("2", "1"), ("7", "8")):
        for i, file in enumerate("abcdefgh"):
            dests = [file] + (["abcdefgh"[i - 1]] if i > 0 else []) + (
                ["abcdefgh"[i + 1]] if i < 7 else [])
            for dest in dests:
                moves.extend(f"{file}{rank}{dest}{next_rank}{p}" for p in "qrbn")
    assert len(set(moves)) == 1968
    return {m: i for i, m in enumerate(moves)}


MOVE_TO_ID = _move_vocabulary()
NUM_MOVES = len(MOVE_TO_ID)


def fen_text(fen: str) -> str:
    """The 77-character board string (same layout as the published labels)."""
    board, side, castling, ep, half, full = fen.split(" ")
    text = side
    for ch in board.replace("/", ""):
        text += "." * int(ch) if ch in "12345678" else ch
    text += ("" if castling == "-" else castling).ljust(4, ".")
    text += ".." if ep == "-" else ep
    text += half.ljust(3, ".") + full.ljust(3, ".")
    if len(text) != BOARD_LEN:
        raise ValueError(f"FEN does not fit the 77-token layout: {fen}")
    return text


def encode(fens: list[str], moves: list[str]) -> np.ndarray:
    """Vectorised tokenisation: (N, 78) uint16 rows of board tokens + move id."""
    texts = "".join(fen_text(f) for f in fens).encode("ascii")
    board = _CHAR_LUT[np.frombuffer(texts, dtype=np.uint8)].reshape(len(fens), BOARD_LEN)
    out = np.empty((len(fens), SEQ_LEN), dtype=np.uint16)
    out[:, :BOARD_LEN] = board
    out[:, BOARD_LEN] = [MOVE_TO_ID[m] for m in moves]
    return out


def bucket_of(win_prob: np.ndarray) -> np.ndarray:
    """Index of the uniform bucket holding each win probability."""
    return np.clip((np.asarray(win_prob) * NUM_BUCKETS).astype(np.int32), 0, NUM_BUCKETS - 1)


# ---------------------------------------------------------------------------
# Model (JAX + Haiku; imported lazily so the tokeniser stays dependency-light)


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    layers: int = 8
    width: int = 256
    heads: int = 8
    mlp_ratio: int = 4

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def build(cfg: ModelConfig):
    """Return a Haiku-transformed ``f(tokens) -> logits (N, 128)``."""
    import haiku as hk
    import jax
    import jax.numpy as jnp

    def forward(tokens):
        tokens = tokens.astype(jnp.int32)
        init = hk.initializers.TruncatedNormal(0.02)
        # Board embedding as one-hot @ table, not a gather: 78 tokens drawn from
        # 31 characters collide constantly, and the gather's scatter-add
        # backward ran 4.6x slower on an A100 (353 vs 76 ms per step).
        with hk.experimental.name_scope("board_embed"):
            table = hk.get_parameter("embeddings", (len(BOARD_CHARS), cfg.width), init=init)
        board = jax.nn.one_hot(tokens[:, :BOARD_LEN], len(BOARD_CHARS), dtype=table.dtype) @ table
        move = hk.Embed(NUM_MOVES, cfg.width, w_init=init, name="move_embed")(
            tokens[:, BOARD_LEN:])
        x = jnp.concatenate([board, move], axis=1)
        pos = hk.get_parameter("pos_embed", (SEQ_LEN, cfg.width), init=init)
        x = x + pos[None]
        head_dim = cfg.width // cfg.heads
        for i in range(cfg.layers):
            h = hk.LayerNorm(-1, True, True, name=f"ln_attn_{i}")(x)
            attn = hk.MultiHeadAttention(cfg.heads, head_dim, w_init=init,
                                         model_size=cfg.width, name=f"attn_{i}")
            x = x + attn(h, h, h)
            h = hk.LayerNorm(-1, True, True, name=f"ln_mlp_{i}")(x)
            h = hk.Linear(cfg.width * cfg.mlp_ratio, w_init=init, name=f"mlp_in_{i}")(h)
            h = jax.nn.gelu(h)
            x = x + hk.Linear(cfg.width, w_init=init, name=f"mlp_out_{i}")(h)
        x = hk.LayerNorm(-1, True, True, name="ln_final")(x)
        return hk.Linear(NUM_BUCKETS, name="value_head")(x[:, BOARD_LEN])

    return hk.without_apply_rng(hk.transform(forward))


def hl_gauss_targets(win_prob, sigma_buckets: float = 0.75):
    """HL-Gauss target histogram: a Normal(win_prob, sigma) integrated per bucket."""
    import jax.numpy as jnp
    from jax.scipy.special import erf

    edges = jnp.linspace(0.0, 1.0, NUM_BUCKETS + 1)
    sigma = sigma_buckets / NUM_BUCKETS
    cdf = 0.5 * (1 + erf((edges[None, :] - win_prob[:, None]) / (sigma * jnp.sqrt(2.0))))
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / jnp.clip(mass.sum(-1, keepdims=True), 1e-8)


def save_params(path, params, cfg: ModelConfig, meta: dict) -> None:
    import json

    flat = {}
    for mod, leaves in params.items():
        for name, arr in leaves.items():
            flat[f"{mod}//{name}"] = np.asarray(arr, dtype=np.float32)
    np.savez(path, __config__=json.dumps({"model": cfg.as_dict(), **meta}), **flat)


def load_params(path):
    import json

    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["__config__"]))
    params: dict = {}
    for key in data.files:
        if key == "__config__":
            continue
        mod, name = key.split("//")
        params.setdefault(mod, {})[name] = data[key]
    return params, ModelConfig(**meta["model"]), meta


class Player:
    """Plays a position: score every legal move, take the best expected value.

    The repetition rule matches the reference engine's: a move that allows a
    threefold claim or a fivefold repetition is scored as a draw (0.5), so a
    winning model does not wander into repetition draws.
    """

    def __init__(self, path):
        import jax

        params, cfg, self.meta = load_params(path)
        self.params = jax.device_put(params)
        model = build(cfg)
        self._apply = jax.jit(model.apply)

    def values(self, board) -> tuple[list, np.ndarray]:
        import jax

        moves = sorted(board.legal_moves, key=lambda m: MOVE_TO_ID[m.uci()])
        tokens = encode([board.fen()] * len(moves), [m.uci() for m in moves])
        padded = np.zeros((_bucket_size(len(tokens)), SEQ_LEN), dtype=np.uint16)
        padded[: len(tokens)] = tokens
        logits = np.asarray(self._apply(self.params, padded))[: len(tokens)]
        probs = np.asarray(jax.nn.softmax(logits, axis=-1))
        return moves, probs @ BUCKET_CENTRES

    def __call__(self, board):
        moves, values = self.values(board)
        for i, move in enumerate(moves):
            board.push(move)
            try:
                if board.is_fivefold_repetition() or board.can_claim_threefold_repetition():
                    values[i] = 0.5
            finally:
                board.pop()
        return moves[int(np.argmax(values))]


def _bucket_size(n: int) -> int:
    # A few fixed batch shapes so JIT compiles at most a handful of times.
    for size in (16, 32, 64, 128, 256):
        if n <= size:
            return size
    return n
