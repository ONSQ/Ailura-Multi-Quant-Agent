# CLAUDE.md

Guidance for Claude Code (and people) working in this repository.

## Purpose

Ailura Multi-Quant Agent is a research framework that re-implements the TradingAgents multi-agent LLM trading paper (arXiv:2412.20138) with added quant controls. Analyst agents feed a bull/bear debate, a research manager, a trader, a three-way risk debate and a portfolio manager, which produces one structured decision per ticker and date. A cost-aware backtester compares that pipeline with the paper's five baselines. It is research only: there is no broker client and no order execution anywhere in the code. Nothing here is investment advice.

## Stack

Python >= 3.10 (CI runs 3.10 and 3.12), pydantic v2, pandas, numpy, typer + rich CLI, setuptools packaging. Optional extras: `anthropic`, `openai`, `yfinance`, `dev` (pytest, ruff, pytest-cov). The default LLM is an offline deterministic heuristic, so everything runs without keys or network.

## Layout

- `ailura/config.py`: `AiluraConfig`, every field overridable by `AILURA_<FIELD>` env vars.
- `ailura/cli.py`: the `ailura` command (`analyze`, `backtest`, `baselines`, `memory`).
- `ailura/agents/`: pydantic schemas (`schemas.py`) and the analyst, researcher, trader and risk agents.
- `ailura/graph/`: `orchestrator.py` (TradingGraph, `sanitize_decision`), `state.py`, `signal.py` (rating to action and weight).
- `ailura/llm/`: `LLMClient` protocol, `heuristic.py` (offline), Anthropic and OpenAI-compatible clients, structured-output helpers, cost ledger.
- `ailura/data/`: provider protocol and `PointInTimeProvider` (`base.py`), synthetic, CSV and yfinance providers, indicators.
- `ailura/memory/`: JSONL decision memory and the reflector.
- `ailura/backtest/`: engine, metrics, baselines, agent strategy wrapper, reports.
- `tests/`: offline, deterministic pytest suite. `docs/PLAN.md`: research summary, gap analysis, roadmap.

## Commands

All verified against `pyproject.toml`, `.github/workflows/ci.yml` and the README.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                 # CI install
ruff check ailura tests                 # lint (CI step)
pytest -q                               # tests (CI step), 35 offline tests

ailura analyze AAPL --date 2024-03-01   # one offline decision
ailura backtest AAPL --start 2024-01-01 --end 2024-03-29 --rebalance-every 1
ailura baselines AAPL --start 2024-01-01 --end 2024-03-29
ailura memory                           # decision-memory stats (currently broken, see gotchas)

pip install -e ".[anthropic]"           # or .[openai] / .[yfinance] / .[all]
```

There is no deploy target. CI runs lint and tests on every push and pull request.

## Environment variables (names only)

- Config: any `AILURA_<FIELD>` from `AiluraConfig`, for example `AILURA_LLM_PROVIDER`, `AILURA_DEEP_MODEL`, `AILURA_QUICK_MODEL`, `AILURA_DATA_PROVIDER`, `AILURA_DATA_DIR`, `AILURA_RESULTS_DIR`, `AILURA_MEMORY_PATH`, `AILURA_MAX_DEBATE_ROUNDS`, `AILURA_MAX_RISK_ROUNDS`, `AILURA_EARLY_STOP_DEBATE`, `AILURA_ANTHROPIC_FALLBACKS`, `AILURA_OPENAI_BASE_URL`.
- Provider SDKs: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENAI_BASE_URL` (read by the SDKs, listed in `.env.example`).

Nothing in the code loads `.env`; variables must be exported in the shell.

## Safety and correctness rules Claude must not weaken

1. **No execution path.** The project has no broker or order code. Do not add live trading or a broker adapter without Owen asking for it explicitly.
2. **Point-in-time guard.** `ailura/graph/orchestrator.py` wraps the data provider in `PointInTimeProvider(..., strict=True)` (`ailura/data/base.py`), which raises `LookaheadError` on any request past the decision date. Keep strict mode on in the pipeline.
3. **Memory without leakage.** `DecisionMemory.recall` in `ailura/memory/store.py` returns only lessons resolved strictly before the decision date.
4. **Decision invariants.** `sanitize_decision` in `ailura/graph/orchestrator.py` forces action to match rating, clamps size to `max_position_fraction`, turns shorts into HOLD unless `allow_short`, and drops stops or targets on the wrong side of price. Model output never skips this step.
5. **Long-only default.** `allow_short` defaults to `False` in `ailura/config.py`, `ailura/graph/state.py` and `ailura/backtest/engine.py`.
6. **Honest backtests.** Commission and slippage (`commission_bps`, `slippage_bps`) apply in `ailura/backtest/engine.py`. Do not zero them to improve results.
7. **Offline by default.** The heuristic LLM and synthetic data are defaults so tests stay deterministic and need no keys. Tests must not call real APIs; real clients are tested against fake SDK objects.

## Conventions and gotchas

- Every agent hand-off is a validated pydantic object in `ailura/agents/schemas.py`.
- Ruff: line length 100, rules E, F, I, B, UP (E501 and B008 ignored).
- yfinance news and fundamentals are not point-in-time; treat those analysts as indicative for past dates.
- CSV data format is documented in `ailura/data/csv_provider.py`.
- Runtime output goes to `results/`, `data/cache/` and `.ailura/`, all git-ignored.
- Known bug: `ailura memory` (and any import that loads `ailura.memory` before `ailura.graph`) fails with a circular import. `ailura/memory/reflection.py` imports from `ailura.graph`, and `ailura/graph/orchestrator.py` imports `Reflector` back. Tests pass because they import the graph first.
- The repo's default branch is `claude/trading-agents-research-plan-daghad`, not `main`.
- The README notes the real-provider clients have not yet run against live APIs from this repo.
