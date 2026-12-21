# Chess interaction events

The shared browser wrapper calls the tracker injected by Publishing and adds
`app: "chess"`. It installs no script, creates no user identifier, and safely
ignores both synchronous failures and rejected tracker promises. Pageviews are
automatic and are not emitted as custom events.

| Event | Properties | Trigger |
| --- | --- | --- |
| `chess_mode_selected` | `mode`: play, arena, bot | Explicit switch to a different tab. |
| `game_started` | `human_color` | First accepted server response with a move or terminal outcome. Merely viewing/resetting an empty White board does not count. |
| `game_completed` | `human_color`, `result`: won/lost/draw/other, `status`, `plies` | Accepted terminal server response, once per game. Result is from the human's perspective. |
| `explanation_completed` | none | An explanation response is successfully displayed, excluding stale responses. |
| `engine_request_failed` | `operation`: start/move/explain; `reason`: waking/error | Current request fails; aborted game/move requests and superseded responses do not count. |
| `arena_started` | `white_type`, `black_type` | First accepted arena step, once per fresh game, not each resume. |
| `arena_completed` | `white_type`, `black_type`, `outcome`: white/black/draw, `plies` | Accepted terminal arena response, once per game. |
| `arena_request_failed` | `white_type`, `black_type`, `category`: network/timeout/server/unknown | Current-generation arena request fails. |

Counts are interaction/outcome counts, not unique-player counts. Starts are
confirmed activity, not button clicks; request failures may precede a start.
Completion funnels exclude abandoned games. Neither move histories, board
positions, prompts, explanations, model credentials, nor account names are sent.
Status and plies do not measure engine strength.

Run the local wrapper/lifecycle regression checks without contacting a tracker
or a model:

```sh
node --test artifacts/chess/src/lib/analytics.test.ts
```

Enable analytics in Publishing settings and publish or republish to collect
these events. In development the tracker is normally absent.