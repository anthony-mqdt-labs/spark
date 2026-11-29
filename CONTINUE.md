# CONTINUE.md — spark

Handoff for an agent resuming **unfinished** work. Completed history is not kept
here: `git log`, `README.md`, and `../bugs/` are the record. Anything that is done
gets deleted from this file rather than annotated. Overwrite at session end.

**State, 2026-11-28.** `main` is the only branch. 690 tests pass. Spec 0004
(hosted providers) is merged; its real-key smoke test is **deferred by the
operator**. Spec 0005 (ChatGPT plan) is verified live (2026-11-26,
`gpt-6-luna`) and now also translates streaming Chat Completions and function
tools (unit-tested only). Four stale registry entries were dropped; the
operator's registry now holds darkcore plus the three hosted providers. The
mlx_lm filter proxy publishes short aliases for store-backed models and rewrites
them to launch paths. Symbiote's JIT compile deadline was raised from a fixed
180 s to a throughput-derived ~594 s (override:
`SYMBIOTE_COMPILE_TIMEOUT_S`).

## Do next — concrete, unblocked

Nothing. The one previously pending task (hosted-provider live smoke) was
explicitly deferred by the operator. Do not restart it without a new instruction.

## Awaiting an operator decision

- **Hosted-provider live smoke (spec 0004 P6), deferred 2026-11-28.** If revived:
  `spark secret set openrouter_api_key` / `deepseek_api_key`, then
  `spark run openrouter` (8100) / `spark run deepseek` (8101) and one
  `curl …/v1/chat/completions` each. Then clear `remaining:` in
  `specs/0004-*/status.yaml`.
- **Live smoke of streaming/tools on the ChatGPT plan.** Translation is pinned
  by unit tests against a fake OpenAI; no live tool/stream call has been made.
- **Local client token on the provider proxy.** Without it, any same-user
  process can spend the hosted-provider keys. Deferred because every consumer
  config would need to send a token (today they only point at a URL).
- **DFlash is wired but parked.** It is an opt-in profile and a net loss at 4-bit
  on this 16 GB box. Worth revisiting on a ≥24 GB machine.
- **pi/omp with static configs cannot name a store-backed model unless the
  mlx_lm filter proxy is on.** With `[server] filter_models=true`, the alias is
  published and rewritten; direct launch still exposes only a path.
- **Hosted-provider follow-ups, deferred by design** (spec 0004 §7): model
  aliasing, upstream connection pooling.
- **`id_token_hint` / `login_hint`** to skip the SIWC account picker; non-function
  tools are unsupported by SIWC itself.

## Deliberately gated — do not implement without the operator

- **spec 0001 `model-fleet-api`** (`wip-research`): sparkd as the machine's model
  fleet authority. Spikes S1–S6 plus four open questions gate any `design.md`.
- **spec 0002 `afm-on-device-runtime`** (`wip-research`): Apple Foundation Models
  as a supervised runtime. Spikes A1–A4 gate it.
- **spec 0003 `sdcpp-image-runtime`** (`wip-research`): proposal only. Spikes
  S1–S6 gate it.
- **Live-verify `mlx_vlm` / `omlx` / `ollama` adapters** — deferred 2026-11-28.

## Environment blockers (last checked 2026-11-26; re-check before acting)

- The ollama daemon was down, so the `pi` research provider was unavailable.
  claude and hermes still serve the research chain.
- `darkcore` needs `$DARKCORE_ROUTER_DIR` set to the router's project root;
  `spark doctor` reports it unavailable until then.

## Adjacent repos

- **symbiote:** JIT compile budget now derived from expected throughput
  (`~594 s`) with a `SYMBIOTE_COMPILE_TIMEOUT_S` override. `cargo test` green.
  Compile requests still cannot be length-capped because SIWC rejects
  `max_output_tokens`; keep compiled slices small if latency matters.
- **banter:** spec 0028 is still `in-flight`, and its recorded follow-up stands:
  the Rust `backend-spark` adapter does not yet read the persisted endpoint
  record (`python/.banter-endpoint.json`). It keeps its environment contract and
  the 8095 default. `minicpm5-2b-8bit` was dropped from spark's registry.
  See `banter/specs/0028-*/{status.yaml,runbook.md}`.

## Orientation — only what a resuming agent needs

- spark supervises already-installed local runtimes, and proxies hosted
  OpenAI-compatible APIs through `shims/provider_proxy.py`. It serves no
  inference itself.
- `README.md` is design truth:
  - §3 has the operator workflows, including hosted providers;
  - §5 is the availability contract;
  - §9 lists the external integrations that break silently;
  - §10 is the decision log (D19 covers providers, D13 the filter proxy).
- Hermes skills (not Claude Code ones) carry some hard-won detail:
  `mlx-inference` and `tui-keybinding-debugging` in `~/.hermes/profiles/dev/skills/`.
  `spark-operations` survives only in an archive (penny profile) and may be stale.
- Tests: `cd ~/Repos/vibes/spark && .venv/bin/python -m pytest`. Isolate with
  `SPARK_HOME=<dir>`. The editable install makes source edits live. Only a
  pyproject dependency change needs `uv tool install --editable ../spark --reinstall`.
- Ports:
  - Consumers point at 8095: nine Hermes configs (`mlx-local`), the pi/omp/opencode
    providers, and banter's env plus its Rust default.
  - Hosted providers prefer 8100 (OpenRouter), 8101 (DeepSeek), and 8102
    (OpenAI via ChatGPT plan), outside the local range [8095, 8099].
