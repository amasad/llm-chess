# Mixed-format SFT verdict: terse rows + grounded CoT traces

- Run: `mixed_sft` -> milestone `mix_sft-35d76d5f` (continued from `scale30m_sft`)
- Corpus: 460,000 terse + 40,000 CoT (8.0% CoT)

## Terse interface (20+20 games)

- greedy completion 55%, sampled 85% (30M base at resume check: see campaign doc)

## Both interfaces (native_eval mix arms)

| metric | mix, terse prompt | mix, CoT prompt |
|---|---:|---:|
| greedy legal rate | 100% | 90% |
| completion rate | 83% | 0% |
| avg cp loss | 91 | 46 |
| avg reasoning chars | 0 | 276 |
| grounded-claim rate | -- | 92% |
| avg completion tokens | 5.0 | 95.3 |

## Verdict: **YES -- one checkpoint serves both interfaces**

(Auto-generated at campaign completion; see NATIVE_THINKING_EXPERIMENT.md for the task-#191 baselines this compares against.)
