# Breaking a searchless LLM chess plateau: literature review and a $1,000 experiment plan

**Research date: 24 November 2026.** Scope: public work from 2023–2026, emphasizing primary papers, appendices, author repositories, and lc0 engineering reports. This is a research report, not an implementation or a reproduction. Dollar budgets below are estimates, not expenditures.

## Executive judgment

**There is no convincing published recipe that reliably adds 200 Elo to an already heavily chess-trained, rank-128 Qwen3-8B policy for $1,000.** There are, however, two reasonably grounded untested changes: **learn actual candidate-conditioned action values rather than move likelihoods**, and **make board geometry explicit**. A short **learning-rate/cooldown sweep** is the cheapest prerequisite because the project's negative continuation results otherwise confound objective/capacity limitations with optimization.

The most decision-relevant measured result is not the famous 2895 headline: **Ruoss et al., Table A4, find +252 Elo for action-value learning and +264 for state-value learning over behavior cloning, with all three trained on the same 40M data points using a 9M model.** Their full-data action-value advantage is +492, but includes much more labeled data. This is unusually close to the requested intervention size, although not the same architecture, initialization, inference cost, or ladder.

Three cautions substantially change the recommendation:

1. **The project's flat 26-bucket value experiments are meaningful negative evidence.** Merely repeating them at 1M examples is not a new idea. A defensible follow-up must change candidate coverage, ranking supervision, representation, or capacity, and first pass an offline ranking test.
2. **Likelihood is not value.** Searching over the model's move probabilities is not the learned-value search used by AlphaZero, lc0, or DeepMind's MAV. Zero Elo from two-ply logprob self-search does not falsify search with calibrated leaf evaluations.
3. **Most LLM chess RL gains are legality, formatting, or puzzle gains.** Always-score already removes illegal choices; direct UCI scoring does not execute a generated chain of thought. Neither category establishes a 200-Elo gain here.

If an external pretrained searchless-chess or lc0 value network is allowed at deployment, adding it is the highest-probability engineering route to a large engine improvement. **It is not evidence that the Qwen policy improved.** Keep that result on a separate “hybrid engine” track.

## 1. What the current evidence does and does not establish

The supplied baseline is approximately 1523 on a **local Stockfish 17 UCI_Elo ladder at 0.05 seconds/move**, using rank-128 LoRA, approximately 40M FEN→best-UCI rows, 8% grounded reasoning examples, teacher-forced likelihood of every legal move, and one-ply terminal guards.

The following are supplied project results, not independently verified literature results: a fivefold-data comparison involving 10M additional rows gave −63 Elo; fresh-data continuation −18; GRPO variants failed to transfer; two-ply likelihood self-search 0; 26-letter value distillation at 60k/1M pairs flat; Inkling-Small and Qwen tied when trained from scratch at 2M rows; on-policy SFT weighting neutral; soft-policy KL mostly sharpened probabilities. The precise “fivefold” denominator and the relationship between unique rows, repeated presentations, and the cumulative 40M are unspecified. Audit these before fitting a scaling law.

These results lower the prior for **more identical SFT, unstructured RL, larger generic backbones, and probability sharpening**. They do not prove that chess knowledge is absent, that rank 128 is saturated, or that a full model is necessary. A tie at 2M examples cannot establish equal asymptotic capacity.

### Rating comparability and experimental power

- Lichess human blitz, Lichess bot blitz, a closed engine tournament, Skill Level, and UCI_Elo are **different scales**. Even the same SF UCI_Elo setting is hardware/time-control dependent.
- A +200 Elo difference corresponds to approximately **76% expected score** against the baseline under the logistic model, not 20% greater move accuracy. A score of 97% would imply approximately +604 Elo against that particular opponent if stable and logistic; it does not convert the project's teacher into a FIDE rating.
- Use paired openings, color swaps, identical terminal guards, and the same fixed SF binary/options/hardware. Report W/D/L, game count, uncertainty, and adjudication rules, not just a fitted Elo.
- For orientation, at 50% score and independent decisive games, 400 games give an approximate 95% Elo interval of ±34; 100 give approximately ±68. Correlated opening pairs, many draws, and multi-opponent fitting alter this calculation. Bootstrap by opening pair.
- Reserve an untouched final ladder. Screen using 5k–10k held-out positions and approximately 100 paired games; promote only survivors to 400–800 games. Offline top-1 accuracy is a screening metric, not the endpoint.

## 2. Evidence ledger

“Not reported” below means that the inspected primary source does not supply a usable accelerator-hour or dollar total; it must not be interpreted as cheap. Source identifiers link to the bibliography.

### 2.1 ChessLLM — Zhang et al., NAACL 2025

**Mechanism.** Fine-tune OpenLLaMA-3B on FEN/best-move text, including later-game positions generated by Stockfish. The paper contrasts “short-round” with “long-round” data; this is largely **game-phase/endgame coverage**, not a demonstrated benefit from giving the model long PGN contexts. Its dataset is described as over 20B tokens; a reported intermediate checkpoint at 2.75B tokens reaches 40.11% best-move accuracy. [S1]

**Measured/claimed gain.** Authors claim approximately **+350 Elo from long-round data** and a final **1788 ±75**. Full-game results are 61W/29L/10D versus Skill 0, 56/37/7 versus Skill 1, and 30/69/1 versus Skill 2, 100 games each. They sample up to ten times, stopping at the first legal move—not engine-ranked best-of-ten. Legality is approximately 99.11% on an in-distribution test at 0.5B training tokens, but over 90% in actual-game sampling.

**Serious rating caveat.** Table 1's claimed 1788 after scoring 30.5% against an opponent listed as 1570–1720 cannot be an ordinary equilibrium Elo estimate above that opponent. At 30.5%, the logistic difference is approximately −143 Elo. The iterative-update methodology and Skill→Elo conversion do not support reading 1788 as directly comparable to this project's 1523. The text also gives inconsistent-looking engine label-generation settings in different sections. Treat the **direction of the coverage result** as a useful hypothesis, not the 350 as a portable effect size.

**Compute.** Billions of fine-tuning tokens on 3B parameters; usable GPU/time/$ total not specified in the inspected paper. Regenerating the large engine-labeled corpus is not a one-week/$1k proposal.

**Applicability.** Moderate for **targeted late-game/conversion coverage**; low for legality improvements, ten-sample retrying, or blindly reproducing its data volume. The baseline already uses FEN and perfect legal selection. Nothing here demonstrates that replacing FEN with full games adds 350 Elo.

### 2.2 Ruoss et al. — “Grandmaster-Level Chess Without Search” / ChessBench / “Amortized Planning”

**These are the same research line, not three independent positive studies.** The final NeurIPS 2024 title is *Amortized Planning with Large-Scale Transformers: A Case Study on Chess*. The repository retains the searchless-chess description. [S2, S3]

**Mechanism.** Extract unique positions from 10M human games; evaluate **every legal action** with SF16 at 50 ms/action. Train scratch transformers on state value V(s), action value Q(s,a), or best action. Flatten FEN's run-length encoded empty squares to a **fixed 77-token state**, use a dedicated single-token move index among 1968 moves, and predict a categorical value distribution, with HL-Gauss target smoothing. Policies choose by **expected value**, not by the log probability of the action string. The main setup specifies no causal masking; it is not simply the Qwen causal-LM setup.

**Reported playing strength.** Their 9M/136M/270M action-value models have internal tournament Elo **2025/2259/2299** and puzzle success **88.9/94.5/95.4%**. The 270M gets **2895 against Lichess humans but 2299 against Lichess bots**. The human/bot discrepancy is discussed explicitly. The project's direct observation that the released model crushes its SF2500 opponent is more relevant to this project than either public rating.

**Target ablations: unusually important quantitative evidence.**

| Comparison, Table A4 | Q(s,a) advantage over BC | V(s) advantage over BC |
|---|---:|---:|
| Same number of source games; Q gets far more rows | +492 ±31 | +257 ±23 |
| Same 40M data points for each target | **+252 ±22** | **+264 ±22** |

The equal-row comparison uses the small 9M model. Action values are **not inherently better than state values** at equal data; their apparent extra advantage largely disappears when row counts are controlled. Moreover, equal row count is not equal inference FLOPs: value-based action selection evaluates multiple candidates, while BC predicts once. The present baseline already spends substantial compute scoring every candidate, making some of this inference penalty less novel here.

Table 2 shows puzzles **83.3% Q vs 77.5% V vs 65.7% BC**, best-action accuracy **63.0/58.5/56.7%**, and ranking Kendall τ **.259/.215/.116** under that ablation setup. HL-Gauss versus L2 gives **82.0 vs 80.8%** puzzles: a modest effect, not a new 200-Elo lever. Value-bin counts 16–256 give roughly **83–84%** puzzles; increasing 26 to 128 bins alone has weak support.

**Data/compute.** Full Q training: **15.3B unique action-value rows, 10M optimizer steps × batch 4096 = 40.96B presentations**, approximately 2.67 epochs. At 79 input tokens, that is approximately **3.2 trillion sequence-token presentations**, not 15B language tokens. At the simple 6NT approximation, 270M dense training is of order **5×10²¹ FLOPs**, before attention/implementation corrections. Paper estimates **8680 serial CPU-days** for labeling. Training accelerator-hours/$ are not supplied in the inspected setup. The 9M equal-row ablation is the affordable conceptual comparison; **reproducing the final 270M training is not**.

**Other useful ablations.** Unique-board uniform sampling gives **83.3% puzzles versus 49.9%** when weighting back toward natural, duplicate-heavy game frequency. This is not ordinary “on-policy reweighting”: it changes diversity substantially. Increasing SF annotation time from .05 to .5 s does not reliably improve puzzle accuracy (**84.0 vs 83.3%**); stronger/deeper labels are not automatically the bottleneck.

**Applicability.** High for testing **cardinal candidate-conditioned supervision and explicit square geometry**. The prior 26-bucket result weakens the transfer prediction but does not match 40M diverse value examples or the all-action setting. Legal soft-policy KL is also not equivalent: it supplies relative probabilities at each board, whereas V/Q supplies comparable utilities across boards, allowing search and explicit bad-move penalties.

### 2.3 ChessGPT — Feng et al., NeurIPS 2023

**Mechanism.** Domain adaptation of approximately 2.8B RedPajama with PGN games, language, annotated games, board-language pairs, then chat instruction tuning. Game collection includes approximately **17.5M Lichess games, 440k professional games, and 3M engine games**, plus approximately 83k video transcripts. Distinguish the **ChessGPT language model** from the separate **ChessCLIP board/text encoder**. [S4]

**Results.** Strong gains in board tracking: real-short BigBench chess tracking **23.2% RedPajama →99.5% ChessGPT-Base**, with over 90% board-similarity performance in the described tracking evaluations. Policy gains are far less impressive: the “general policy” scores are often in the low/mid-50s against an approximately 50% random-policy reference. The paper does not establish a competitive full-game Elo gain of 200.

**Compute.** 3B continued pretraining plus chat tuning over a large multimodal-in-source corpus; verified end-to-end accelerator-hours/$ unavailable here. Game counts are collection size, not evidence all were consumed once at a stated compute budget.

**Applicability.** Evidence that task-specific pretraining builds a board world model, not evidence for increasing the current 8% natural-language slice. The project's 40M move labels and legal scorer already address a different task. Auxiliary board/transition supervision is testable; open-ended chess commentary is low priority.

### 2.4 Karvonen's chess-GPT and the separate “Chess Llama” project

**Karvonen, 2024.** A **50M** scratch character-level GPT trained on PGN reaches approximately **1300 Elo after one day on four RTX3090s**, **99.8% legal moves**, and approximately **1500 after a few more days**. The blog reports experiments on 5M synthetic games and 16M Lichess games; some analyzed models consume **60B input characters**, so the one-day first milestone must not be confused with every final experiment. Linear probes recover piece locations and player strength; this is evidence for learned state representations, not a controlled PGN-versus-FEN playing-strength comparison. Ratings are estimated from SF settings and have the usual calibration limitations. [S5]

**Chess Llama, separate authors/blog.** Scratch Llama-style network on approximately **3M elite games ending in mate**, **1974-token move vocabulary**, UCI move history, outcome prefixed. Reported **1350–1400**, **99.1% legal**, **18 hours on one L4**, five epochs. This is an engineering report, not a peer-reviewed matched ablation; its publication date was not established from the fetched page. The source's tokenization/history/model/data changes are confounded; it does not establish a gain from switching Qwen's tokenizer or from selecting only checkmates. [S6]

**Applicability.** Small chess specialists are affordable. Neither result suggests that adding PGN to the present FEN input will exceed 1723, and both illustrate why legality can look excellent while policy strength remains modest. Do not call these two projects the same model.

### 2.5 Maia and Maia-2 — human modeling, not engine maximization

**Mechanism.** Original Maia (2020, outside the requested date window but necessary context) learns rating-specific human move distributions with a residual-network policy/value model. Maia-2 (NeurIPS 2024) unifies skill levels using **skill-aware attention**, a residual board backbone, policy/outcome/auxiliary heads, and both players' ratings. It uses **one current board instead of six historical boards**. [S7]

**Results and cost.** Maia-2's **23.3M** model is trained on **168.93M games /9.15B positions**, taking approximately **13 days on 2×A100-80GB =624 A100-hours**. It improves human move matching by approximately **2 percentage points overall**. On one reported test grouping, Maia-2 averages **53.25% versus 52.74%** for the same architecture with the smaller dataset; the subset uses **21.31M games /1.18B positions**. That large data multiplier gives a modest accuracy increment, not a demonstrated 200-Elo increase.

**Applicability.** Auxiliary attacked-square/piece information and canonical side-to-move orientation are useful architectural hypotheses. **Human-match accuracy is not playing strength**, and deliberately matching weaker human mistakes is not this engine's goal. Maia-2's success with one board is evidence against treating long history as a universal requirement. Repetition state remains relevant and should be supplied separately.

### 2.6 lc0 policy transformers, BT4, and Chessformer

**Chronology.** The lc0 engineering report is from **February 2024**. It now identifies the formal **ICLR 2026 “Chessformer: A Unified Architecture for Chess Modeling”** paper as its successor; do not backdate the final paper to 2024–25. [S8, S9]

**Mechanism.** A bidirectional encoder with **64 square tokens**, board/history feature planes, side-to-move canonicalization, attention-based source/destination policy, and board-dependent geometric attention bias (“Smolgen”/GAB). Supervised targets include **MCTS visit distributions plus value/outcome**, not only the single winning action. This differs substantially from a causal text decoder using variable-length FEN BPE.

**Measured gains.**

- The 2024 report gives raw-policy improvement over T78 CNN: BT1 **+13**, BT2 **+123**, BT3 **+179**, BT4 **+270 Elo**. BT4 has **191.3M parameters /7.613 GFLOPs per position**, versus T78 **194.5M /12.45 GFLOPs**. Architecture, training evolution, and scale are bundled; +270 is not a clean square-tokenization effect.
- The 2026 paper's matched small-model ablation gives absolute positional encoding **0**, relative bias **+40**, GAB **+83 Elo**, with puzzles **61.0→64.2%**. These are approximately 4M models, trained **1.4M steps ×batch 2048, four days on one A100** each. **This is the cleaner architectural effect, and it is below 200.**
- Its main comparison gives raw policies **2374 Chessformer vs 2096 CNN** (+278) in that tournament; value-only action selection **2466 vs 2168**. Full-engine search performance improves **over 100 Elo**, a different number from raw-policy strength.
- Maia-3, also in the 2026 paper, reaches **57.1% human matching at 79M** versus a prior 355M search-enabled model's **55.9%**; it is not an Elo claim.

**Compute.** Main Leela-CF uses **6M training steps**, with learning-rate drops from .002 to .0003 at 4.49M, then .00003 at 5.47M. The source does not give a usable complete cost for this run plus its self-play oracle. The fixed training dataset comes from an April 2024 lc0 run using a **100M transformer and 600 search nodes/move**; the expensive self-play stage cannot be omitted from an honest end-to-end cost. Maia-3 79M takes approximately one week on 8 A100s, not one inexpensive GPU-week.

**Applicability.** Strong support for chess geometry and structured action heads; weak support for reproducing the entire model with Qwen LoRA. GAB and square embeddings cannot simply be installed through a text-only LoRA API. An **expanded-board text representation** is an inexpensive approximation, not the published intervention. A small separate square-token policy/value model is feasible but changes the engine's architecture.

### 2.7 Searchformer / search-trace and MCTS distillation

**Searchformer, Lehnert et al., 2024.** Train an encoder-decoder to emit **A* search executions**, not merely solution paths; bootstrap shorter successful traces by drawing **32 generations/task**, retaining the shortest optimal one, then further tuning. Reported **93.7% optimal Sokoban solutions**, using **26.8% fewer search steps than the A* reference**. Models include 15M/46M/175M; each bootstrapping stage adds **10k updates** and costly generation. This is **Sokoban/maze work, not a chess Elo result and not MCTS**. Inspected sections do not provide a sufficient end-to-end GPU-hour total. [S10]

**MCTS distillation in chess.** lc0 provides direct domain evidence: train the policy on search visit distributions and train a leaf value on outcomes/strong search evaluations. This can turn expensive search into a cheap policy, but its repeated self-play training budget is enormous. The project's legal-move KL experiment already tested one related relative-policy approach and found sharpening only. Switching the name to “MCTS distillation” does not supply missing counterfactual values or a better teacher.

**Applicability.** Low for an immediate always-score gain from longer traces. Search traces are more promising if they encode **alternative actions, refutations, and leaf utilities**, followed by distillation into the **exact direct-scoring policy**. Free-form rationalization of a known best move is a weaker signal. No cited Searchformer result justifies predicting +200 Elo here.

### 2.8 DeepMind — “Mastering Board Games by External and Internal Planning with Language Models”

**December 2024 preprint; ICML 2025 publication.** The scratch **MAV 2.7B /MAV-small 1B** models learn multi-action-value outputs, transitions, and a best-action tie-breaker across chess/Chess960/Connect Four/Hex. They are game-domain models, **not pretrained natural-language assistants with a small chess adapter**. Chess alone has approximately **3.1B positions and 54.3B action values**, with another **1.2B Chess960 positions /20.9B values**; MAV consumes 1.9 epochs. [S11]

**External search results, within the same internal tournament:**

| Agent | Internal Elo | Gain vs MAV mean scoring |
|---|---:|---:|
| MAV, no search | 1367 | — |
| 100 MCTS simulations | 1435 | +68 |
| 250 | 1542 | +175 |
| 500 | 1592 | **+225** |
| 1000 | 1633 | **+266** |
| 2000 | 1707 | **+340** |

The often quoted external estimates **2923→3209** are fitted to Stockfish's published blitz anchors, although the paper explicitly warns that the models **could not meet those blitz time controls**. SF opponents receive **two seconds/move**, unlike this project's 50 ms. The robust takeaway is the internal improvement and its **hundreds-to-thousands of value-model calls/move**.

**Internal search.** Fine-tune MAV on **60% original data /40% serialized minimax traces**, **20k updates ×batch 512**, varying breadth up to four and depth two. Strength rises with trace budget, but the numerical curve is primarily a figure; no exact portable +200 is claimed here. Crucially, internal-search games stop at a **1200+ cp advantage** rather than requiring checkmate because the trace training did not teach efficient conversion. This materially limits comparisons with the present engine's conversion failures.

**Applicability.** High conceptual relevance for real V/Q search, low for copying its training scale or inference budget. The baseline's two-ply **logprob** experiment does not test this mechanism. Neither does one-ply mate filtering. To preserve the spirit of an LLM chess engine, evaluate the same LLM's learned value; a frozen expert value is a separately labeled hybrid.

### 2.9 Chess RL and RLVR, 2025: separate identities, separate metrics

**Hwang et al., “Can Large Language Models Develop Strategic Reasoning? Post-training Insights from Learning Chess.”** Qwen2.5-3B/7B and Llama3.1-8B, GRPO, FEN+legal SAN moves, approximately **19.2k puzzle-derived training examples**. Dense rewards use the released ChessBench **270M Q model**, not newly discovered knowledge from self-play. All models plateau around **25–30% full-puzzle accuracy**; approximately 1k o3 reasoning traces improve form but do not raise the final RL plateau reliably. **4×A100-80GB ×14 hours =56 A100-hours per RL run**, versus approximately four A100-hours for the small rationale-SFT run. No demonstrated +200 full-game Elo. [S12]

Its representation ablations matter: **SAN works substantially better than UCI** in this low-data RL setting; **FEN vs PGN vs both changes little**. Explicit legal-move lists are important there. Those results are not universal after 40M UCI-supervised rows, and legal-list prompting is not the same as this engine's external legal enumeration.

**“ChessR1” is ambiguous.** The KRAFTON **Chess-R1 repository** belongs to the Hwang line; it is not independent corroboration. A separate **ethanlim04/Chess-R1** project trains Llama3.2-3B-Instruct with full SFT+GRPO. It reports **16→54→77% legality**, **1→14→15% correct puzzle first moves**, baseline/SFT/SFT+RL respectively, on 1k validation puzzles. Hardware is **2×A5000 ×5h SFT plus ×36h RL**. It is an author repository, not a validated competitive-Elo paper. Its modest +1 percentage point correctness from RL is especially relevant to a legal scorer. [S13, S14]

**“Can LLMs play chess with RL” / “Strategic reasoning in chess with RLVR.”** These descriptions do not uniquely identify additional papers in the searched primary sources. Do not manufacture independent results under these names. Hwang/KRAFTON is the directly matching strategic-RLVR study; the independent Chess-R1 project and ChessArena provide additional identifiable evidence.

**ChessArena, 2025 preprint /2026 ACL.** Particularly relevant because it trains **Qwen3-8B**. Its 2025 version reports Qwen3-8B-Chess at approximately **1776 Glicko vs base Qwen3-8B 1335** in its arena, but with large intervals, mixed model modes, sparse matches, and an arena anchored around Maia—not the project's SF ladder. It is **SFT plus RL against an undertrained base**, not RL-only improvement on a 40M-row expert policy. A reported rule-understanding breakdown rises **70.5→79.0**, **51.9→52.6**, **45.3→50.1** on its three metrics. The workflow uses approximately **21k non-thinking distilled samples**, corrections, and **56k RL boards**. Training reports **8×H800-80GB for approximately 60 hours/run =480 H800-hours**. At even $2/hour this is approximately $960 before teacher generation/evaluation. It does not substantiate a cheap RL-only +200 here. [S15]

### 2.10 Important 2026 update: grounded reasoning and an actual chess LoRA comparison

Tang et al., **“Grounded Chess Reasoning in Language Models via Master Distillation”**, adds evidence unavailable in the early 2025 papers. Use Stockfish master solutions to guide a language teacher into generating concise, grounded candidate analysis; full-tune Qwen3-4B and then apply modified DAPO. [S16]

- **39,609 SFT /39,585 RLVR samples**, tactical-theme balancing, **4×H100**. SFT uses up to ten epochs, max sequence 1024, cosine LR 1e−5 with 10% warmup; RL has 32 rollouts and max response 512. End-to-end GPU-hours, teacher bill, and total cost are not specified.
- SFT **40.9%→48.1% after RL**, on **900 puzzle first moves**, not full-puzzle sequences or full-game Elo. Do not compare 48.1 directly to Hwang's 25–30 or ChessBench's 95.4: the evaluation protocols differ.
- The same paper directly compares SFT methods: **LoRA rank16 32.1%, rank64 38.8%, full fine-tune 40.9%**. Full tuning improves **2.1 points over rank64**, versus 8.8 over rank16. There is **no rank128 comparison and no measured Elo delta**. This is evidence for a possible capacity effect, not proof that full tuning will solve this project's plateau.
- The deployment model **generates approximately 178 response tokens on average**, including reasoning. Always-score on the first UCI answer **does not run that computation**. With 8% reasoning examples, the current system may be training a capability its deployment path rarely invokes.

**Applicability.** Interesting for a separate generated-reasoning candidate selector, or to distill a better reasoner back into direct move ranking. Lower priority than representation/optimization/objective controls given the existing grounded slice and failed RL transfer.

## 3. Cross-cutting conclusions

### 3.1 Representation: distinguish five interventions often conflated

| Change | Evidence | Likely relevance here |
|---|---|---|
| FEN →full PGN history | PGN specialists work; Hwang finds little difference among FEN/PGN/both | Weak prior for ≥200; longer context adds reconstruction burden and cost |
| Compressed FEN →fixed 64-square occupancy text | ChessBench expands run lengths; lc0 uses square tokens; no matched Qwen ablation | Worth a small matched adaptation; removes shifting offsets and implicit counting |
| Native learned square embeddings /2D geometric attention | Chessformer matched GAB result +83 Elo; bundled policy gain ≈270 | Strong architectural rationale, but unavailable as a text-only LoRA switch |
| UCI →SAN action strings | Better low-data RL in Hwang; successful scratch UCI models elsewhere | Small matched pilot only; pretrained SAN advantage may vanish after 40M UCI rows |
| Add side-to-move canonicalization/history state | Maia/lc0 use board flipping; repetitions/history affect true game state | Plausible simplification; must remap moves, castling, en passant correctly |

For an API-only pilot, **retain FEN and append a stable rank/file-labeled board** or use separated piece/empty characters in fixed square order. Verify the actual Qwen tokenizer: 64 squares do not necessarily equal 64 tokens. A per-square encoding such as `a8=br ... h1=wr` is explicit but much longer than 64 tokens; do not budget it as a 64-token board. An expanded rank representation with separators is a cheaper compromise. Include side-to-move, castling, en passant, halfmove clock, and repetition features; FEN alone is not sufficient for threefold repetition.

Do not change format only at evaluation and call the resulting regression a representation test. Adapt on matched data and compare equal examples **and actual billed tokens**.

### 3.2 Action value is not policy confidence, and classification is not a free win

The present score is

`S(s,a) = sum_t log p(token_t(a) | prompt(s), preceding action tokens)`.

This is a valid sequence-likelihood ranking if serialization, prompt boundary tokenization, terminators, and token masks are consistent. It is **not a utility estimate**. In particular:

- Local temperature scaling after scores are computed cannot change the argmax; neither can any monotone transform of the complete score. Do not fund this as a strength experiment.
- Mean-token logprob is a different heuristic, not the correct probability of a move. UCI promotions and BPE boundaries may expose a bug or a token-prior bias, but shorter-token bias is not automatically an implementation error.
- A candidate-value model predicts `P(z | s,a)` and ranks `sum_z midpoint(z) P(z|s,a)`, or a calibrated equivalent. Ranking by the likelihood of a chosen letter, the modal bin alone, or the logprob of an action string is not that operation.
- Q(s,a) sees **bad legal alternatives explicitly**. BC on the best move does not reveal whether the runner-up is equivalent or a queen blunder. A win-percent value can saturate in winning states and fail conversion; retain a best-move/tie-breaking or mate-distance auxiliary objective.
- 26 equal bins give approximately 3.85-percentage-point resolution for hard labels. Expected-bin decoding can interpolate, so coarse bins are not by themselves a sufficient explanation for failure. ChessBench's 16-bin result is already strong.

Audit the previous value experiment for **side-to-move sign, candidate versus successor-state semantics, expectation decoding, balanced value distribution, close-candidate ranking, and saturation** before buying more data. Use game-disjoint/on-policy tests. If the value model cannot beat the current policy at identifying the worse of a good move and a 200-cp blunder, search will not rescue it.

### 3.3 Full fine-tuning, LoRA, and LR schedules

There is now direct but limited chess evidence from C1 above. More general evidence from **Biderman et al., “LoRA Learns Less and Forgets Less” (2024)** is stronger for large domain shifts than for chess specifically. In code continued pretraining, rank256 LoRA at **20B tokens reaches HumanEval .224**, versus full-tuning **.263**; rank256 at 20B approximately matches full-tuning at **4B (.218)**. In code instruction tuning, rank256 can match full-tuning around **.498**, while ranks16/64 reach **.358/.417** at four epochs. Full weight changes can have **10–100× the rank of typical adapters**. [S17]

This supports a capacity hypothesis but not an Elo forecast. **Rank128 is already above the “typical low rank” in many comparisons**, and a domain-task-specific higher-rank solution is not guaranteed. Targeting attention and MLP modules, adapter scaling, training embeddings, and rank should be audited before “LoRA is the bottleneck” is accepted.

The same study emphasizes independently tuned learning rates and cooldowns. lc0's successful training uses large LR drops. Neither source isolates a chess cooldown Elo gain; nonetheless **never having tested LR scheduling leaves an important confound**. A short low-LR branch is much cheaper than full pretraining. A low LR can also simply do nothing; checkpoint selection must use held-out playing strength and severe-blunder rate, not just lower CE.

**Tinker constraint:** full-weight tuning, adding output heads/embeddings, replacing attention masks, and extracting hidden states are not capabilities to assume from `create_lora_training_client`. If unavailable, use exported/merged weights and self-hosting for full tuning, or a separate small specialist. Repeatedly merging and adding new LoRA adapters could increase cumulative effective rank only if export/reinitialization is supported, but is not a controlled substitute for full tuning.

### 3.4 Data scale and compute: why 40M is both large and small

- Forty million best-action labels is substantial domain supervision, not a light instruction-tuning run. It is still much smaller in target information than **15.3B Q labels**, and is not directly comparable to “10M games.”
- ChessBench's main run consumes approximately **41B row presentations**, versus an unspecified number for this engine. Measure unique boards, candidate actions, phases, duplicates, and revisits separately.
- More data with the same learning rate and a longer unfinished schedule is not a controlled scaling comparison. Conversely, the negative project results mean more of the same should not receive the whole budget.
- Deduplication/coverage is a stronger literature-supported data hypothesis than prioritizing easy/many on-policy positions. ChessBench's weighted natural distribution markedly worsens puzzles, while the project's on-policy reweighting was neutral.
- Generating deeper Stockfish labels everywhere is poor value: ChessBench's tenfold annotation-time increase did not consistently improve the small-model ablation.

### 3.5 Search with learned value: useful only with an evaluator and a budget

ChessBench itself gives **lc0 raw-policy 2292 versus lc0 400-simulation MCTS 2858 (+566)**; AlphaZero **1777→2470 (+693)** in its tournament. Those are mature, jointly trained policy/value systems, not promises for Qwen. MAV's **+225 at 500 calls /+340 at 2000** is a more directly LM-shaped example.

For this engine, use legal transitions from python-chess, retain terminal/repetition guards, and search with **state utility at leaves**, correct sign alternation, transposition caching, and batched evaluations. Start with top-4 root choices and all forcing replies or a small reply set plus a missed-reply audit. Move-probability products favor common lines, not necessarily good ones. Selective top-k search can prune the only tactical defense; compare to an unpruned oracle diagnostic.

Hundreds of 8B API evaluations **per move** can exceed both a one-week evaluation budget and reasonable latency. A small learned V head/specialist evaluated locally is much more practical. Stronger search with a borrowed expert evaluator must be reported as a hybrid baseline, not evidence of internally acquired Qwen planning.

## 4. Budget assumptions and gates

**Observed current pricing, not a historical guarantee.** The fetched Tinker model-pricing page lists Qwen3-8B at **$0.44/M training tokens**, **$0.195/M prefill**, **$0.60/M sampled tokens**, and warns that forward-only calls through training clients are billed at the training rate. Pricing can change. Verify account pricing before launch. [S18]

Examples at $0.44/M:

- 1M examples ×150 actual tokens =150M billed tokens →**$66** for one training pass.
- 4M ×150 =600M →**$264**.
- 1M ×300 explicit-square tokens =300M →**$132**.
- 10k boards ×30 legal candidates ×150-token independently rescored prompts =45M tokens →approximately **$19.80** at the training-forward rate, before additional targets/terminators. Shared-prefix batching may lower computation, but do not assume it lowers billing without measurement.
- At 500 independently evaluated nodes/move, 80 plies/game, 400 games, and 150 tokens/node, one tournament is **2.4B tokens**, approximately **$1,056** at that rate, before root-policy scoring. That alone breaks the budget.

For self-hosted estimates below assume rented **A100-80GB at $1.5–$3/GPU-hour** and H100-class hardware approximately **$2.5–$5/hour**; these are planning assumptions, not live quotes. A four-GPU box for 24 hours costs roughly $240–$480 at the latter rates. Storage, CPU labeling, and downloads are additional. Full 8B Adam training generally requires sharding/offload and substantially more than one 80GB GPU; LoRA's small trainable count does not make its forward/backbone computation free.

API throughput/queueing is unknown. Wall times below assume roughly 5k–20k processed training tokens/s in aggregate where relevant and enough inference concurrency; **benchmark 1k examples before committing**. No recommendation requires spending $1,000 before a falsification gate.

## 5. Ranked experiments for this engine

Ranking balances the probability of a meaningful gain, evidence quality, and **cost to learn whether to stop**. Elo ranges are **subjective plausible outcomes relative to the current 1523 on the same ladder**, not confidence intervals, not literature measurements, and not additive. Harm is possible for every training intervention; ranges below describe useful surviving branches, with regressions explicitly discarded. None has a well-supported >50% chance of +200. Schedule/data audits can be executed before the higher-ranked expensive branches.

### 1. Counterfactual candidate-value distillation, with a ranking gate

**Hypothesis.** The hard-best-move likelihood objective loses utility information that an explicit Q(s,a) target can teach, even though the earlier small/coarse value run failed.

**Mechanism.** First reproduce the prior value decoder correctly on a fixed test. Then sample 100k–300k diverse boards, including real policy mistakes; label **best move, current policy choice, dangerous runner-up, and a randomly chosen legal alternative** with the existing strong teacher or the released ChessBench evaluator. Expand only after the pilot to approximately **2–4M candidate pairs**. Use expectation over verified single-token value labels (32–128 bins, not necessarily 128 new tokens), plus a small **pairwise good-vs-blunder ranking loss** and retained best-action CE/tie-break objective. A custom scalar/head implementation requires self-hosting; API-only bucket supervision is possible but all-bin scoring may be expensive. Keep the final direct-Q selector and the original likelihood selector as distinct variants.

**Expected gain.** **0–300 Elo**, with ≥200 plausible but far from assured. Justification: controlled ChessBench +252/+264 at 40M rows; much smaller pilot and prior value failures warrant a substantial discount. This is not a claim that bins or KL alone will help.

**Cost/time.** Pilot **$25–$60**, full branch **$180–$330 training**, approximately **$40–$90 evaluation/labels**, **1–3 days**. Budget assumes approximately 150–180 tokens/pair and reuse of public/existing teacher values rather than deep engine labeling of every action. A 40M-pair Qwen run is not in this budget.

**Cheapest falsification.** Under **$30**, test 5k boards with matched high/low-quality alternatives. Require a clear reduction in ≥200-cp blunder selection and a positive paired candidate-ranking margin versus the existing 26-bucket model. If it only changes confidence/calibration, stop. Do not proceed to MCTS.

### 2. Fixed-square representation under the exact legal-move scorer

**Hypothesis.** Variable-length compressed FEN makes spatial relationships unnecessarily hard to learn through LoRA.

**Mechanism.** From the same checkpoint, matched branches on approximately 250k–500k boards: current FEN; FEN+expanded 64-square ranks; optional side-to-move-canonicalized expanded board. Keep the UCI target/scoring rule unchanged. Train on 1–2M rows only if the pilot wins. Audit castling, en passant, promotions, flipped move mapping, and exact tokenizer lengths. A native 64-square transformer is a separate architectural baseline, not this pilot.

**Expected gain.** **0–250 Elo**; central expectation is below 200. Chessformer supports geometry but its controlled GAB gain is +83, and its approximately +270 bundled result does not isolate text representation. The strongest justification here is potential relief of a severe representation bottleneck, not a measured Qwen effect.

**Cost/time.** Pilot **$40–$90**, surviving branch **$120–$250 including evaluation**, **1–2 days**; explicit per-square labels can double or triple token cost.

**Cheapest falsification.** **$15–$30**, matched 100k–200k-row adaptations plus 2k geometry-sensitive held-out positions. Reject if board/attack consistency improves but direct UCI severe-blunder rate and candidate ranking do not. Do not rely on out-of-distribution prompting without adaptation.

### 3. LR/cooldown sweep on the best existing checkpoint

**Hypothesis.** The plateau/negative continuation reflects a nonconverged or overly aggressive optimizer, not an information ceiling.

**Mechanism.** Four short, data-identical branches: current-LR control; approximately 0.3× LR; 0.1× LR; short linear/cosine decay to approximately 0.03× current LR. Use about 100k–250k rows per branch, include a direct-move-only control if the current CoT mixture changes response modes, and select on held-out regret plus games. Preserve optimizer state consistently or explicitly test the reset.

**Expected gain.** **0–120 Elo**, with a rare **200+** if training is seriously misconfigured. No cited paper measures a 200-Elo schedule-only gain. Ranked highly because it is cheap and removes a confound for experiments 1/2/4.

**Cost/time.** **$35–$80 including screening**, **4–12 hours**; one winning continuation may add $30–$60.

**Cheapest falsification.** **$10–$20**, evaluate saved checkpoints/adapter interpolation and run two tiny low-LR branches. If candidate margins, game-phase regret, and paired games remain flat despite falling CE, stop optimizing the schedule.

### 4. Capacity experiment: rank128 versus higher rank/full weights, not a blind 8B rerun

**Hypothesis.** The adapter constrains the representation change needed for chess.

**Mechanism.** Audit current target modules first. If supported, compare rank128 versus rank256/512 with matched initialization, examples, LR sweeps, and adapter scaling. **Support is a prerequisite**, not an assumed Tinker feature. Otherwise export/merge the current checkpoint and perform a short **full 8B fine-tune** with sharded Adam, alongside a matched rank128 control. A cheaper 1–3B full-vs-LoRA pilot can test mechanism but cannot establish an 8B gain.

**Expected gain.** **0–220 Elo**, low confidence. C1 shows just **2.1 first-move accuracy points full vs rank64** and no rank128 test; general-domain CPT shows larger capacity gaps. Do not infer 200 from “full tuning is better.”

**Cost/time.** Module/rank audit plus tiny pilot **$20–$50**; larger-rank API pilot **$50–$140** if supported. A real 8B full-weight pilot is approximately **$200–$500**, **1–2 days** with four capable GPUs, after a throughput/memory benchmark. Export limitations can block this branch; do not spend the week working around an unsupported API.

**Cheapest falsification.** **$20–$50**, deliberately overfit a 20k–50k-board, game-disjoint diagnostic corpus and compare training/held-out candidate-ranking errors. If rank128 already fits it easily, that falsifies a simple capacity explanation on that corpus, although not on 40M rows. If full tuning cannot improve even its optimization fit, stop.

### 5. Genuine learned-value search, conditional on experiment 1 passing

**Hypothesis.** A good value estimator can correct tactical choices that likelihood self-search could not.

**Mechanism.** Run cached/batched **16/64/256-node** PUCT or narrow negamax with legal transitions and leaf V/Q, correct viewpoint, exact terminal/repetition handling, and a fixed per-move budget. Benchmark **a frozen released ChessBench/lc0 value as an oracle-positive control**, but report that only as a hybrid. The actual Qwen-only claim must use its own learned values; a locally trained small value specialist changes the architecture and should be labeled accordingly.

**Expected gain.** **0–350 Elo conditional on a useful evaluator**; ≥200 becomes plausible only once value ranking is demonstrably better than the base policy and enough search fits the inference budget. MAV needs approximately **500 simulations for +225**, not two plies of logprob multiplication. A strong borrowed evaluator could exceed this substantially; that would not be an LLM learning result.

**Cost/time.** Local small-value screening **$20–$60**, **0.5–2 days**; selected full evaluation **$60–$180**. An 8B API 500-node full tournament can exceed **$1k by itself** and is rejected under the current budget. Use cheap offline gates and local batching before games.

**Cheapest falsification.** **$10–$25**, 1k recorded blunder positions: compare no search, same-budget learned-value search, and expert-value search, including the percentage where top-k excludes the correct reply. If even expert values cannot rescue the candidate set, fix search coverage rather than retrain.

### 6. Diversity/conversion curriculum, not more generic or merely on-policy rows

**Hypothesis.** Repeated openings, value saturation, or a late-game coverage deficit dominate losses.

**Mechanism.** Deduplicate and stratify existing rows by board, game phase, material, advantage, and tactical motif. Build a small replay mix preserving general play while adding **winning-but-hard-to-convert**, defensive, underpromotion, and quiet-endgame positions from actual failures. Retain a best-move/mate-distance or progress target where win% is saturated. Avoid a purely “hardest positions” curriculum; it may be unlearnable and the grounded-reasoning paper finds balanced themes better.

**Expected gain.** **0–180 Elo**, ≥200 only if the loss audit reveals a dominant correctable conversion failure. ChessLLM claims +350 but its calibration is suspect; ChessBench gives strong puzzle evidence for deduplication, not a known transferable Elo amount. Neutral on-policy reweighting lowers the prior but does not test phase-specific supervision.

**Cost/time.** **$50–$130**, **1–2 days**, using 500k–1M curated/replayed examples and existing teacher annotations.

**Cheapest falsification.** **$10–$20**, replay 50–100 current games and quantify loss attribution. If endgame/conversion problems are uncommon, or many “missed best moves” are equivalent alternatives, do not construct a large endgame corpus.

### 7. Structured refutation/PV distillation into the direct policy

**Hypothesis.** The current 8% grounded CoT has too little counterfactual content or is mismatched to always-score inference.

**Mechanism.** On 20k–50k diverse errors, obtain short verified traces containing a candidate, a forcing reply, a refutation/leaf value, and final best move. Train a trace-generating branch and **distill its verified choices back into the direct UCI scorer**. Compare to the identical final-move-only dataset and unchanged grounded-CoT control. Do not count a better generated explanation as an improvement in the direct scorer.

**Expected gain.** **0–150 Elo**, low confidence; ≥200 is speculative. C1's SFT+RL puzzle gain and Searchformer's planning gain support structured process supervision, but neither measures improvement of an already trained legal-scored policy at this budget. This project already tried grounded reasoning and RL, so the burden of proof is high.

**Cost/time.** **$60–$180**, **1–3 days**, assuming short traces and existing engine PVs; unrestricted frontier-teacher generation can exceed the budget. A full C1/DeepMind internal-search reproduction is not proposed.

**Cheapest falsification.** **$10–$25**, use existing grounded traces to compare direct scorer versus executed-trace answer on 500 errors, checking legal tactical steps independently. If executed reasoning cannot beat direct scoring, or direct-policy distillation erases the benefit, stop.

## 6. Recommended one-week allocation

The seven full experiments are **alternatives, not a shopping list**. To stay below $1,000:

1. **Day 1:** audit scoring/value semantics, deduplication, phase failures, and obtain a reproducible paired baseline. Spend at most **$80** including quick evaluation.
2. **Days 1–2:** short LR sweep, fixed-square pilot, and candidate-value pilot. Cap combined pilots at **$150**.
3. **Days 3–4:** choose **one** winning training direction, cap at **$300**. If no pilot wins offline and in the first paired games, stop rather than spending the balance on generic continuation.
4. **Day 5:** optional locally evaluated value-search positive control or a small capacity diagnostic; cap **$100**. Do not run an expensive 8B full-tune simultaneously unless it replaces the main branch.
5. **Days 6–7:** preregister final variant, run held-out paired ladder and baseline head-to-head, cap **$220**; retain approximately **$150 contingency**.

**Total ceiling: $1,000.** A full-weight 8B branch replaces, rather than supplements, the $300 training and optional $100 slot and may require a smaller final evaluation budget.

**Success criterion:** a reproducible increase from approximately 1523 to **at least 1723 on the unchanged internal ladder**, supported by paired results and uncertainty, without changing terminal adjudication or sneaking an expert value model into the “Qwen-only” label. Do not combine projected gains arithmetically. The literature makes the target plausible; it does not make it probable under every constraint.

## Citation URLs

- **[S1]** Zhang et al. (2025), *Complete Chess Games Enable LLM Become A Chess Master*. Final venue: https://aclanthology.org/2025.naacl-short.1/ ; inspected full text: https://arxiv.org/html/2501.17186v2
- **[S2]** Ruoss et al. (2024), *Amortized Planning with Large-Scale Transformers: A Case Study on Chess*. https://arxiv.org/html/2402.04494v2 ; NeurIPS: https://proceedings.neurips.cc/paper_files/paper/2024/hash/sample-efad6ca8a6c6-Abstract-Conference.html . Especially Tables 1, 2, A2, A4; Appendices A.2, A.3, B.5.
- **[S3]** DeepMind searchless-chess code/data/checkpoints: https://github.com/google-deepmind/searchless_chess
- **[S4]** Feng et al. (2023), *ChessGPT: Bridging Policy Learning and Language Modeling*. https://arxiv.org/html/2306.09200 ; repository: https://github.com/waterhorse1/ChessGPT
- **[S5]** Karvonen (2024), *Chess-GPT's Internal World Model*. https://adamkarvonen.github.io/machine_learning/2024/01/03/chess-world-models.html ; follow-up: https://adamkarvonen.github.io/machine_learning/2024/03/20/chess-gpt-interventions.html
- **[S6]** *Chess Llama—Training a tiny Llama model to play chess*, author engineering report: https://lazy-guy.github.io/blog/chessllama
- **[S7]** Tang et al. (2024), *Maia-2: A Unified Model for Human-AI Alignment in Chess*. https://arxiv.org/html/2409.20553v2 ; implementation: https://github.com/CSSLab/maia2
- **[S8]** Monroe/lc0 (2024), *Transformer Progress*. https://lczero.org/blog/2024/02/transformer-progress/ ; comparative puzzle discussion: https://lczero.org/blog/2024/02/how-well-do-lc0-networks-compare-to-the-greatest-transformer-network-from-deepmind/
- **[S9]** Monroe et al. (2026), *Chessformer: A Unified Architecture for Chess Modeling*. https://arxiv.org/html/2605.19091 ; ICLR proceedings PDF: https://proceedings.iclr.cc/paper_files/paper/2026/file/sample-e04b1fce8534-Paper-Conference.pdf
- **[S10]** Lehnert et al. (2024), *Beyond A*: Better Planning with Transformers via Search Dynamics Bootstrapping*. https://arxiv.org/html/2402.14083v2
- **[S11]** Schultz et al. (2024 preprint /2025 ICML), *Mastering Board Games by External and Internal Planning with Language Models*. Inspected preprint: https://arxiv.org/html/2412.12119v1 ; final venue: https://proceedings.mlr.press/v267/schultz25a.html
- **[S12]** Hwang et al. (2025), *Can Large Language Models Develop Strategic Reasoning? Post-training Insights from Learning Chess*. https://arxiv.org/html/2507.00726v3
- **[S13]** KRAFTON Chess-R1 repository, associated with the strategic-reasoning research line: https://github.com/krafton-ai/Chess-R1
- **[S14]** Separate Chess-R1 author project, Llama3.2-3B: https://github.com/ethanlim04/Chess-R1
- **[S15]** Liu et al. (2025 preprint /2026 ACL), *ChessArena: A Chess Testbed for Evaluating Strategic Reasoning Capabilities of Large Language Models*. Inspected 2025 version: https://arxiv.org/html/2509.24239v2 ; final venue PDF: https://aclanthology.org/2026.acl-long.360.pdf . Version-specific numbers above refer to v2, not a claim that all later versions are identical.
- **[S16]** Tang et al. (2026), *Grounded Chess Reasoning in Language Models via Master Distillation*. Inspected June 2026 revision: https://arxiv.org/html/2603.20510 ; Tables 3, 5–7.
- **[S17]** Biderman et al. (2024), *LoRA Learns Less and Forgets Less*. https://arxiv.org/html/2405.09673v2 ; artifacts: https://github.com/danbider/lora-tradeoffs
- **[S18]** Tinker official model pricing, fetched during this review: https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing
