# Explanation quality across the dual-format fleet

Measured by `chess_trainer.explain_bench` on the frozen pack (`r1z2_evalpack_v1`, 40 positions × 3 sampled traces @ T=0.5, the serving explain policy). Groundedness is the scripted piece-on-square check; hedging is the annotator-waffle marker share. Never judged by legal rate alone.

Flag threshold: grounded-claim rate < 0.60 (`EXPLAIN_GROUNDED_MIN`). The explain default auto-pick now prefers the best-grounded scored entry — currently **mixe_sft-9f150c7a**.

| checkpoint | grounded claims | hedging | avg reason chars | verdict |
|---|---|---|---|---|
| `mixe_sft-9f150c7a` | 100% (26 claims) | 0% | 254 | explains |
| `mix_sft-35d76d5f` | 93% (29 claims) | 0% | 253 | explains |
| `mixf2_sft-ac642915` | 87% (349 claims) | 0% | 447 | explains |
| `mixf_sft-b6b6e54f` | 80% (414 claims) | 0% | 410 | explains |
| `commscale_sft-bf6c5d9c` | 71% (38 claims) | 1% | 243 | explains |
| `mixf3_sft-7f114281` | 58% (67 claims) | 0% | 150 | flagged (waffle) |
| `abd24_sft-3743ecdf` | 32% (47 claims) | 2% | 154 | flagged (waffle) |
| `abd16_sft-a2715bc9` | 32% (19 claims) | 0% | 155 | flagged (waffle) |
| `prodv3_sft-c803d175` | 19% (16 claims) | 8% | 175 | flagged (waffle) |

## Sample transcripts

### `mixe_sft-9f150c7a`

> Black is on move here in the opening. The best move looks like Qg5 (the queen goes from h5 to g5). It leaves white with a clear advantage (+1.73), with a likely line Qg5 g3 Qh4 Qh3. Qh6 is a close second, but this is cleaner. I commit to it.
>
> — grounded 0/0 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

> It is Black's turn (the opening). The strongest try is fxg4 (the pawn goes from f5 to g4, taking the pawn on g4). After it, it leaves White with a large advantage (+5.34); play might continue fxg4 Qg3 Qxg3 Qg3. The alternative Qxg4 is worse, giving up about 0.72 pawns. I commit to it.
>
> — grounded 1/1 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

### `mix_sft-35d76d5f`

> Black to move in the opening. The strongest try is fxg4 (the pawn goes from f5 to g4, taking the pawn on g4). After it, it leaves White with a large advantage (+5.18); play might continue fxg4 Qg3 Qh4+ Kd2. The alternative Qf6 is worse, giving up about 1.48 pawns. I commit to it.
>
> — grounded 1/1 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

> Black is on move here in the opening. I like fxg4 (the pawn goes from f5 to g4, taking the pawn on g4). It leaves black with a clear advantage (+1.17), with a likely line fxg4 Qxg4 Qxg4 Rxh5. Qxg4 is playable but concedes roughly 1.78. So I'll play it.
>
> — grounded 1/1 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

### `mixf2_sft-ac642915`

> There are no immediate checks; Black’s queen on h5 is attacked by the g4-pawn, while the knight on f5 attacks the bishop on g8, and White’s queen attacks the b7-pawn. 20...fxg4 exploits the undefended pawn with tempo, eliminating the attacker and winning material. The move 20...Qxg4 is inferior because White can answer hxg4, winning the queen with check, while a queen retreat would leave Black’s q
>
> — grounded 1/3 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

> There are no immediate checks; Black’s queen on h5 is attacked by White’s g4-pawn, while White’s queen attacks the undefended black pawn on f5. Black should exploit this immediately by capturing the advanced pawn with ...Qxg4, winning a pawn before White can consolidate. Moves such as 20...Qh6 or 20...h6 merely move the queen and leave the pawn alive, while 20...Qxg4? loses the queen to ...Qxg4.
>
> — grounded 2/2 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

### `mixf_sft-b6b6e54f`

> There is no immediate check, but White’s g4-pawn attacks the black queen on h5, while the f5-pawn attacks the white g4-pawn; the queen itself is not under immediate attack. Black should play 20...fxg4, removing the pawn and preserving the queen’s attack on h5. The capture is safe because White has no effective recapture on g4. For example, 20...f4 merely attacks the queen and allows it to retreat,
>
> — grounded 1/1 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

> There is no immediate check, but White’s pawn on g4 is attacking the bishop on h5 and the pawn on f5, while the g4-pawn is also under attack. Black should play 2...fxg4, removing the dangerous pawn and restoring material balance. The capture is safe because the f5-pawn is not under attack. The alternative 2...f4? fails to 2.gxh5, since the pawn on h5 is not adequately protected. Therefore, the bes
>
> — grounded 2/4 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

### `commscale_sft-bf6c5d9c`

> This is the point where White's advantage begins to go down. The pawn sacrifice allows Black to trade off the attackers and put the queens on the board.
>
> — grounded 0/0 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

> Black captures the pawn and threatens QxQh5.
>
> — grounded 0/0 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

### `mixf3_sft-7f114281`

> Black should immediately capture the loose pawn with 13...fxg4, winning the pawn because White’s queen on f3 can recapture on g4.
>
> — grounded 1/1 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

> Black’s queen on h5 is hanging to Qxg4, while the queen on h5 is attacked by the queen on f3 and the pawn on g4. 3...fxg4 removes the attacking pawn and leaves the queen on g4 vulnerable to g4.
>
> — grounded 4/5 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

### `abd24_sft-3743ecdf`

> The pressure on the g4 square is now a problem, but it's not bad since the queen is protected by the rook.
>
> — grounded 0/0 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

> Here, the rook is on a6, and the queen is on the h-file, so it is better to take it with the queen
>
> — grounded 0/0 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

### `abd16_sft-a2715bc9`

> Now we are a knight up, and we are a pawn up.
>
> — grounded 0/0 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

> Now black has a clear way to defend the pawn and the knight is pinned to the king.
>
> — grounded 0/0 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

### `prodv3_sft-c803d175`

> White's queen is pinned to the queen. The only piece of the king is the queen.
>
> — grounded 0/0 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

> Black's king is now pinned to the queen side. White's queen is pinned.
>
> — grounded 0/0 (`r4rk1/pp5p/3pp3/5p1q/3P2P1/2P1PQ2/PP3PP1/R3R1K1 b - - 0 23`)

