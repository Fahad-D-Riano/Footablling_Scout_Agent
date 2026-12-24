# Touchline | Football scouting and match forecasting

**Match lab** estimates the probabilities of a home win, draw and away win, then explains how
each team's form and strength affect the score distribution. The Python model uses 12 seasons
of public results from five European leagues. It reduced multiclass log loss by **7.0%** versus
historical league rates on 1,751 held-out matches. The advantage over a stronger Elo model was small.

The separate scouting desk helps staff decide where to coach, rotate, trial a reserve or scout
a signing. Both the forecast and the demo squads work offline. Neither requires an API key.
The optional hosted analyst can propose a training experiment but cannot execute transfers
or make release decisions.

## Start on Windows

Double-click **[Start Touchline.cmd](./Start%20Touchline.cmd)** once the environment is installed.
Keep its console open while using the dashboard. Press Ctrl+C there to stop.

For a fresh installation, run these commands in PowerShell from the project folder (tested on Python 3.13):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -I -m pip install -r requirements.txt
& '.\Start Touchline.cmd'
```

The server binds to `127.0.0.1` only. The app opens on **Demo squads**, with 60 fictional
players. No credentials or network calls are needed for this mode.

## Match lab | Two-minute demo

Select **Data source > Match lab**, or [open Match lab locally](http://127.0.0.1:8501/?source=Match+lab)
when the server is running on the default port. The bundled model uses real match results,
not the fictional scouting data.

1. **Matchup:** start with Arsenal hosting Liverpool. Compare the three outcome probabilities
   with the six most likely scores. A 1-1 draw can be the single most likely score while
   *all home-win scores combined* are more likely. Select **Swap** to change the venue.
   These are hypothetical rematches using the final 2025-26 team states, not live fixtures.
2. **Replay:** select Arsenal at home against Liverpool. Inspect the inputs from before
   8 January 2026, then **Reveal result**. The model favoured Arsenal but assigned a 24.2%
   chance to a draw. The match finished 0-0. Swapping here selects the other league fixture,
   with a different date and different inputs.
3. **Model report:** compare both baselines, inspect the calibration chart and download the
   match-level predictions. `hg` and `ag` are actual goals. The three `p_` columns are model
   probabilities; `prior_` columns are historical league frequencies in the same outcome order.

### Held-out results

Training: **19,827** matches through 25 May 2025. Test: **1,751** recorded matches from
15 August 2025 to 24 May 2026. The split is by season, not a random shuffle.

| Predictor | Outcome accuracy | Log loss | Multiclass Brier |
| --- | ---: | ---: | ---: |
| Touchline: Poisson + low-score adjustment | **51.8%** | **0.9956** | **0.5931** |
| Multinomial logistic regression on Elo difference | 51.6% | 0.9971 | 0.5947 |
| Historical home/draw/away frequencies per league | 44.0% | 1.0710 | 0.6476 |

Accuracy measures the most likely **outcome**, not the exact score. Log loss averages the
negative natural log of the probability assigned to the observed outcome. Brier sums the
three squared probability errors per match, then averages across matches. Lower is better
for both. The relative log-loss reduction against league rates was 7.04%; a paired bootstrap
of the 37 calendar weeks with games gave an approximate 95% interval of 4.96% to 8.95%
(2,000 resamples, seed 42). This interval does not compare Touchline with Elo or establish
performance on future seasons.

**Where it struggles:** 445 games ended level, but a draw was never the model's highest
probability. Only five of nine predictions above 90% confidence were correct. The model
does not know about injuries, lineups, cup games or shot quality. Its predicted goal rates
are not shot-based xG. It cannot assess individual players.

### How the model works

* [OpenFootball](https://github.com/openfootball/football.json/tree/d2e7f3a19cc33c927bc094a6206e6251475cfa20)
  publishes public-domain results. [The frozen CSV](./data/matches.csv) contains 21,578
  full-time scores from the Premier League, La Liga, Bundesliga, Serie A and Ligue 1.
  The import reconciles club aliases, counts each fixture once and rejects duplicate games.
  It excludes unscored fixtures rather than treating missing scores as draws: 101 in Ligue 1
  2019-20, ten in Serie A 2024-25 and one in Ligue 1 2025-26.
* [Feature generation and inference](./forecast.py) freeze both teams' states before each
  kickoff. Elo updates use home advantage and margin of victory. Scoring and conceding
  averages give the latest match 8% weight; points form gives it 25%. Between seasons,
  returning teams retain 80% of their rating and goal-rate deviations, and form resets.
  New entrants start at 1,425 Elo after the initial 1,500-Elo season.
* [Training](./train_forecast.py) fits a shared scikit-learn Poisson regression to two rows
  per match, one per team. Venue, Elo difference, attack, opposition defence, form difference
  and league determine the two goal rates. A Dixon-Coles adjustment redistributes probability
  among 0-0, 0-1, 1-0 and 1-1 without changing the marginal goal distributions.
* Three expanding-window validation folds (2022-23, 2023-24, 2024-25) select the lowest
  mean log loss across nine combinations of regularization and low-score adjustment.
  The winning settings were `alpha=0.01` and `rho=-0.10`. The final fit uses all earlier
  seasons, including the validation years. During testing, coefficients stay frozen but team
  states update after each result, as they would when forecasting one fixture at a time.
* [The JSON artifact](./data/forecast.json) includes the coefficients, all validation results,
  held-out metrics, source revision and a checksum of the CSV. [The app](./match_lab.py)
  checks the snapshot, reconstructs the forecasts with NumPy and caches them locally.
  No model pickle, training service or hosted AI is needed for inference.

### Reproduce training

Use the project environment (Python 3.13 tested; the training dependency needs 3.12+).
Run from this folder. The first training command uses only the bundled CSV. The optional
second command downloads the pinned public archive and rebuilds both data files.

```powershell
.\.venv\Scripts\python.exe -I -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -X utf8 .\train_forecast.py
# Optional: refresh from the same OpenFootball revision
.\.venv\Scripts\python.exe -X utf8 .\train_forecast.py --download
```

Restart the app after rebuilding to clear the cached model. A different source revision
requires a new coverage audit and benchmark; the current snapshot is not a live feed.

## Scouting desk demo

1. Keep **Harbour Athletic**, **4-3-3**, **540 minutes**, and **EUR 30m** per signing.
2. In **Pathways**, compare the midfield with reserve Noel Idris, then open **Attack**.
   A high rate from 270 minutes should not displace a better-supported option.
3. Lower the cap to EUR 10m. The attack recommendation changes from scouting Rui Navas
   to checking a fee. Test an estimate for an unpriced player, then reset it in the sidebar.
4. Open **Player report** to see a specific drill and what to remeasure. **Download staff report**
   saves a plain-text brief. Download from **AI brief** to include a generated hypothesis.

## Connect data

| Data source | What it actually covers |
| --- | --- |
| Match lab | Offline forecast, historical replay and out-of-time evaluation on the bundled five-league snapshot. Does not use scouting inputs. |
| League results | Select a competition and year, then **Load results**. [OpenFootball](https://github.com/openfootball/football.json) provides public-domain scorelines for the Premier League, La Liga, Bundesliga, Serie A and Ligue 1. No key. The view compares scoring and conceding per match, shows recent points and flags incomplete coverage. No player performance is inferred from scores. |
| API-Football | Set `API_FOOTBALL_KEY`. Pick a league and season, **Find clubs**, then **Add squad**. Add rivals to build the market, including clubs in other leagues. For a B team choose its competition (or **Other league ID**), enable **Reserve team** and select its loaded parent. Only recorded players with positions and minutes are imported. |
| CSV upload | Use [demo.csv](./demo.csv) as the template. Include first teams, reserves and rivals in one file. Useful where the provider lacks academy coverage or quotes. Data stays in the current session. |

OpenFootball can lag or omit results. The app uses only completed fixtures, not live scores.
The results and player views are separate. API-Football uses the [API-Sports v3](https://www.api-football.com/documentation-v3)
`/teams` and `/players` endpoints. Fetching a team list uses one call; adding a squad uses one
call per page, capped at five pages per squad. An error rejects that import, not the clubs already loaded.
Plan access, coverage and quotas vary; try a historical season if necessary.
An appearance in a season is **not** proof of a current contract, registration or availability.
Reserve affiliation is chosen by the operator, not inferred from a similar name.

### CSV contract

Use UTF-8, comma-separated values, at most 2 MB. One competition per first team, one season
per file and one row per player/club/squad. Required columns:

* `uid`: stable player ID across clubs and squads; `name`, `club`, `league`: display names.
* `season`: four-digit start year; `squad`: `first` or `reserve` (use the parent `club` for both).
* `role`: `GK`, `DEF`, `MID` or `FWD`; `minutes`: non-negative whole minutes.

Optional season totals: `goals`, `on_target`, `key_passes`, `tackles`, `interceptions`, `duels`,
`duels_won`, `saves`, `conceded`, `yellow`, `second_yellow`, `red`. Use event **counts**, not rates.
Optional `fee_m` is an estimate in EUR millions. Blank means unknown, not zero.
Do not include confidential scouting notes, personal contact details or private messages.

## How to interpret the recommendations

* Compare only like positions. An individual needs the selected minutes. The team rate pools
  qualifying counts and denominators, requiring at least 75% of that unit's recorded minutes.
  Outfield volumes are per 90 minutes. Duel win percentage needs 20 duels. The save-rate proxy
  needs 15 shots faced, estimated as saves plus goals conceded.
* Each metric uses the median of at least three eligible players from the other loaded first teams.
  Same-league peers are preferred; otherwise the app labels a pooled benchmark. This can be
  a small or biased comparison set, not a league-wide percentile. A zero median gives no relative signal.
* For shared IDs the selected club takes precedence, then first-team records, then the most minutes.
  A reserve or transferred player cannot also be the same club's external target.
* Use the largest relative shortfall per unit. At 10% below the median, look for a senior option
  meeting it, then a reserve trial. Without either, coach gaps below 20%, otherwise scout an
  in-budget alternative, request a missing fee or widen the search. Rank on the focus indicator,
  not overall player quality. The cap is per player, not a combined window budget.
* Formation sets cover targets: one backup goalkeeper, two extra defenders and midfielders,
  and one extra forward. Potential surplus requires enough measured players left after review,
  fewer than half the position leader's minutes and below-target output. Check injuries, roles,
  playing time, registrations and loan plans with staff before acting.
* These thresholds are screening heuristics, not predictions of potential. Verify roles and video:
  no automatic correction for quality of opposition, age group, possession, tactical duty or shot quality.

## Optional hosted services

### Connect OpenAI on Windows

1. Sign in to [OpenAI API keys](https://platform.openai.com/api-keys) in your own browser.
   Select a project and **Create new secret key**. Copy the key when shown. The project needs
   permission to create Responses and access to the model. Check [API billing](https://platform.openai.com/account/billing/overview)
   before running the analyst; it is separate from a ChatGPT subscription.
2. Double-click **[Set up OpenAI.cmd](./Set%20up%20OpenAI.cmd)**. Paste the key in the console
   and press Enter. Input is hidden, including while pasting. Blank input cancels.
3. Start Touchline and open **AI brief**. If it was already open, click **Recheck saved key**.
   Loading a key does not check it with OpenAI. **Run analyst** makes paid API requests.

The helper stores `Touchline.OpenAI` encrypted in Windows Credential Manager for your Windows
account on this PC, not in the project or a system-wide environment variable. Other processes
running under your account may access it. Use only a trusted Windows account. Run setup again
to replace it, or remove `Touchline.OpenAI` under **Credential Manager > Windows Credentials >
Generic Credentials**. Removing the local copy does not revoke the key on OpenAI's website.

### Environment variables

Set any overrides locally **before starting** the app. Do not put keys in source files or chat.
Restart after changing environment variables. Use only data you are permitted to process.

| Variable | Purpose |
| --- | --- |
| `API_FOOTBALL_KEY` | Direct [API-Football](https://dashboard.api-football.com/) key, not a RapidAPI key. |
| `OPENAI_API_KEY` | Optional override for the saved Windows key. Required on other platforms for the [OpenAI Responses API](https://developers.openai.com/api/docs/guides/function-calling). |
| `OPENAI_MODEL` | Optional Responses model with strict function calling; defaults to `gpt-5.4-mini`. |
| `GUARDIAN_API_KEY` | Enables bylined football article links via [The Guardian Open Platform](https://open-platform.theguardian.com/). |

The hosted agent chooses which unit to inspect, compares pathways and can investigate a second unit
before filing a brief. The app checks that both tools were used on the chosen position. Only the
selected assignment, roles, numeric evidence, screening outcomes and generic coaching prompts are sent.
No player/club names, identifiers, exact fees, card counts, media posts or articles are provided to the model.
The client requests `store: false` and limits a run to five requests. This is not a guarantee of zero
provider retention. Do not submit sensitive data. Confirm AI-generated hypotheses with match footage.

**Player report** on imported squads provides a separate public source review. Guardian searches send
the public name to that provider. Bluesky receives the specified public handle only; the app looks for
the player name locally among up to 50 recent feed entries, excluding reposts. Only dates, bylines/handles
and links are retained as citations. Check identity, original publication, context, corrections and
official notices. Cards are on-field records, not character judgements. No source can trigger a personnel
decision. Session data and fee scenarios are temporary; download a report to keep the analysis.

## Development

```powershell
.\.venv\Scripts\python.exe -I -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -X utf8 -m coverage run --source=. --omit='test_*.py,.venv\*' -m unittest discover
.\.venv\Scripts\python.exe -m coverage report --fail-under=80
.\.venv\Scripts\ty.exe check .
```

On Windows, if `ty` cannot locate `win32cred`, point it to the pywin32 stubs bundled with
the VS Code Pylance extension:

```powershell
$stubs = Get-Item "$env:USERPROFILE\.vscode\extensions\ms-python.vscode-pylance-*\dist\typeshed-fallback\stubs\pywin32" | Select-Object -Last 1
.\.venv\Scripts\ty.exe check . --extra-search-path $stubs.FullName
```

Tests use local fixtures and mocked provider responses, not live keys. There is no hosted deployment
or CI configured. [feeds.py](./feeds.py) validates inputs; [scouting.py](./scouting.py) computes the
comparisons; [agent.py](./agent.py) controls tool calls; [reports.py](./reports.py) formats the evidence;
[streamlit_app.py](./streamlit_app.py) owns the session and UI.
