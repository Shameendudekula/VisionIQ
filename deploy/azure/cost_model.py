"""Monthly cost estimate for the scale-to-zero Azure deployment (docs/cloud-deployment.md).

    python3 deploy/azure/cost_model.py            # the three standard scenarios
    python3 deploy/azure/cost_model.py --json     # machine-readable

These are ESTIMATES from list prices and usage assumptions, not measurements of a cloud bill,
and nothing here is a spending cap: Azure bills what runs. The only hard stop is the Azure for
Students spending limit (the subscription is disabled when the credit is used up).
Prices: Azure Retail Prices API for Austria East, where the deployment runs (Container Apps
Consumption, Azure Files Standard LRS transaction optimised, Log Analytics), read 2026-12-28.
Container Apps compute there is about 29% dearer than Sweden Central ($0.000024 per vCPU-s).
Re-read them before relying on this.

Billing facts used (Microsoft Container Apps billing documentation):
- A replica that exists because of a scale rule (minReplicas = 0) is billed at the ACTIVE rate for
  every second it runs. Idle rates apply only to replicas kept by minReplicas > 0 (none here).
- Jobs are billed at the active rate while a replica runs.
- The monthly free grant (180,000 vCPU-s, 360,000 GiB-s, 2 M requests) is per subscription. Whether
  an Azure for Students subscription receives it is NOT documented. The CONSERVATIVE figure (no
  grant) is the one to plan with until the first invoice shows otherwise; the with-grant figure is
  shown only for comparison.
- Environment management ("Management (hour)", $0.10 per hour, a meter effective 2026-11-01):
  the pricing page applies it to Dedicated profiles, private endpoints and planned maintenance;
  this environment has none of them (Consumption profile only, no VNet, no maintenance window),
  so it is not counted. Microsoft's billing page is ambiguous, so check the first day of usage
  for this meter (docs/cloud-deployment.md#costs); if it appears, it is about $73 per month.
"""

import argparse
import json
from dataclasses import asdict, dataclass

VCPU_S = 0.000031  # USD per active vCPU-second (Austria East)
GIB_S = 0.000004  # USD per active GiB-second (Austria East)
REQUESTS_PER_M = 0.40
GRANT_VCPU_S = 180_000
GRANT_GIB_S = 360_000
GRANT_REQUESTS = 2_000_000
FILES_GB_MONTH = 0.0577
FILES_WRITE_PER_10K = 0.015
FILES_READ_PER_10K = 0.0015
LOGS_FREE_GB = 5.0
LOGS_PER_GB = 2.99


@dataclass(frozen=True)
class Sizing:
    api_vcpu: float = 1.0  # api 0.5 + relay 0.25 + notifier 0.25
    api_gib: float = 2.0
    ml_vcpu: float = 1.5
    ml_gib: float = 3.0
    api_cooldown_s: float = 180  # HTTP scale rule: last request -> scale to zero
    ml_tail_s: float = (
        60 + 120 + 60 + 15
    )  # idle detection + wake TTL + KEDA cooldown + poll
    ml_start_s: float = (
        60  # container pull/start + first model load (cloud: unmeasured)
    )
    sweep_runs: int = 240  # every 3 hours
    sweep_s: float = 60  # per run, two 0.25 vCPU / 0.5 GiB containers
    sweep_vcpu: float = 0.5
    sweep_gib: float = 1.0


@dataclass(frozen=True)
class Usage:
    sessions: int
    session_min: float = 8.0  # time the API app is kept busy by one visit
    ml_share: float = 0.5  # visits that run at least one analysis or live session
    ml_busy_min: float = 4.0  # inference time per such visit
    overlap: float = (
        0.0  # fraction of visit time that overlaps another visit (shared replica)
    )
    requests_per_session: int = 400
    media_gb: float = 1.0
    file_writes: int = 50_000
    file_reads: int = 200_000
    log_gb: float = 0.5


def estimate(usage: Usage, sizing: Sizing = Sizing()) -> dict[str, float]:
    solo = 1.0 - usage.overlap
    api_s = usage.sessions * solo * (usage.session_min * 60 + sizing.api_cooldown_s)
    ml_visits = usage.sessions * usage.ml_share * solo
    ml_s = ml_visits * (sizing.ml_start_s + usage.ml_busy_min * 60 + sizing.ml_tail_s)
    vcpu_s = (
        api_s * sizing.api_vcpu
        + ml_s * sizing.ml_vcpu
        + sizing.sweep_runs * sizing.sweep_s * sizing.sweep_vcpu
    )
    gib_s = (
        api_s * sizing.api_gib
        + ml_s * sizing.ml_gib
        + sizing.sweep_runs * sizing.sweep_s * sizing.sweep_gib
    )
    requests = usage.sessions * usage.requests_per_session

    def compute(grant: bool) -> float:
        free_v, free_g, free_r = (
            (GRANT_VCPU_S, GRANT_GIB_S, GRANT_REQUESTS) if grant else (0, 0, 0)
        )
        return (
            max(0.0, vcpu_s - free_v) * VCPU_S
            + max(0.0, gib_s - free_g) * GIB_S
            + max(0.0, requests - free_r) / 1e6 * REQUESTS_PER_M
        )

    storage = (
        usage.media_gb * FILES_GB_MONTH
        + 0.6 * FILES_GB_MONTH  # model share: checkpoints (~0.55 GB)
        + usage.file_writes / 1e4 * FILES_WRITE_PER_10K
        + usage.file_reads / 1e4 * FILES_READ_PER_10K
    )
    logs = max(0.0, usage.log_gb - LOGS_FREE_GB) * LOGS_PER_GB
    return {
        "api_hours": round(api_s / 3600, 1),
        "ml_hours": round(ml_s / 3600, 1),
        "vcpu_s": round(vcpu_s),
        "gib_s": round(gib_s),
        "requests": requests,
        "compute_with_grant": round(compute(True), 2),
        "compute_without_grant": round(compute(False), 2),
        "storage": round(storage, 2),
        "logs": round(logs, 2),
        "total_with_grant": round(compute(True) + storage + logs, 2),
        "total_without_grant": round(compute(False) + storage + logs, 2),
    }


SCENARIOS = {
    "60 sessions": Usage(sessions=60),
    "300 sessions": Usage(sessions=300, overlap=0.2, media_gb=2.0),
    "1000 sessions": Usage(sessions=1000, overlap=0.35, media_gb=4.0, log_gb=1.5),
}


# ── Upstash Redis commands (free plan: 500K per month) ────────────────────────────────────
# Per-unit counts MEASURED locally with redis-cli MONITOR (docs/cloud-deployment.md,
# "Measurements"); commands run inside Lua scripts count once, connection commands not at all.
UPSTASH_FREE = 500_000
KEDA_POLL_S = 30  # LLEN on the wake list, every poll, also while scaled to zero
CMD_WAKE_CYCLE = 140  # one runtime start-to-scale-in with no work
CMD_JOB = 40  # one analysis job, API + broker + worker (estimate from the e2e residual)
CMD_AUTH = 20  # register/verify/login with rate limiting
# One live frame over HTTP (Celery task, frame/result keys, limiter): before the WebSocket change.
CMD_FRAME_HTTP = 23
CMD_FRAME_WS = (
    6.2  # one frame over the WebSocket channel: 6 commands + idle worker polls (after)
)
CMD_LIVE_SESSION = (
    12  # ticket, user and deployment slots, start and final allowance checks
)
CMD_LIVE_MINUTE = (
    2  # the per-minute charge of camera time and the runtime-allowance check
)
LIVE_FPS = 6.0  # measured end-to-end rate of the live e2e tests


@dataclass(frozen=True)
class RedisUsage:
    sessions: int
    jobs_per_session: float = 3
    live_share: float = 0.3  # visits that open the live camera
    live_s: float = 30  # seconds of live camera per such visit
    live_ws: bool = (
        True  # every camera mode over the WebSocket (the cloud build); False: HTTP
    )


def redis_month(u: RedisUsage) -> dict[str, float]:
    fixed = 30 * 86_400 / KEDA_POLL_S
    per_visit = CMD_WAKE_CYCLE + u.jobs_per_session * CMD_JOB + CMD_AUTH
    frame = CMD_FRAME_WS if u.live_ws else CMD_FRAME_HTTP
    per_session = CMD_LIVE_SESSION + CMD_LIVE_MINUTE * u.live_s / 60 if u.live_ws else 0
    live = u.sessions * u.live_share * (u.live_s * LIVE_FPS * frame + per_session)
    total = fixed + u.sessions * per_visit + live
    return {
        "keda_polling": fixed,
        "visits": u.sessions * per_visit,
        "live": live,
        "total": round(total),
        "share_of_free": round(total / UPSTASH_FREE, 2),
    }


# ── compute bounded by the application's limits (main.bicep defaults): not a spending cap ──
ML_RUNTIME_BUDGET_S = (
    36_000  # VISIONIQ_ML_MONTHLY_RUNTIME_BUDGET_S: ML uptime, idle tails included
)
MONTH_S = 30 * 86_400


def ceiling(
    sizing: Sizing = Sizing(), ml_budget_s: float = ML_RUNTIME_BUDGET_S
) -> dict[str, float]:
    """Worst cases, no grant, from the APPLICATION's limits (not Azure spending limits). The ML
    runtime is meant not to run longer than its budget whatever anyone
    does (it meters itself and stops renewing its wake-up). The API app has no such cap in the
    application: anything that sends it requests keeps a replica (HTTP scale rule), so its
    always-on cost is shown as the residual risk the budget alerts and the pause procedure cover."""
    ml = ml_budget_s * (sizing.ml_vcpu * VCPU_S + sizing.ml_gib * GIB_S)
    api_with_ml = ml_budget_s * (sizing.api_vcpu * VCPU_S + sizing.api_gib * GIB_S)
    sweeps = (
        sizing.sweep_runs
        * sizing.sweep_s
        * (sizing.sweep_vcpu * VCPU_S + sizing.sweep_gib * GIB_S)
    )
    api_always_on = MONTH_S * (sizing.api_vcpu * VCPU_S + sizing.api_gib * GIB_S)
    return {
        "ml_budget_hours": round(ml_budget_s / 3600, 1),
        "ml_at_budget": round(ml, 2),
        "api_while_ml_runs": round(api_with_ml, 2),
        "sweeps": round(sweeps, 2),
        "capped_total": round(ml + api_with_ml + sweeps, 2),
        "api_always_on": round(api_always_on, 2),
        "ml_always_on_without_budget": round(
            MONTH_S * (sizing.ml_vcpu * VCPU_S + sizing.ml_gib * GIB_S), 2
        ),
    }


LIVE_BUDGET_S = 7_200  # main.bicep liveMonthlyBudgetSeconds


def live_ceiling_commands(budget_s: float = LIVE_BUDGET_S) -> int:
    """Most Upstash commands the camera can use in a month under the deployment's allowance."""
    return round(budget_s * LIVE_FPS * CMD_FRAME_WS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = {name: {"usage": asdict(u), **estimate(u)} for name, u in SCENARIOS.items()}
    redis_rows = {
        f"{n} sessions, {label}": redis_month(RedisUsage(sessions=n, **kw))
        for n in (60, 300, 1000)
        for label, kw in (
            ("no live", {"live_share": 0.0}),
            ("30% live 30 s, HTTP (before)", {"live_ws": False}),
            ("30% live 30 s, WebSocket (cloud)", {}),
        )
    }
    if args.json:
        print(
            json.dumps(
                {
                    "sizing": asdict(Sizing()),
                    "scenarios": rows,
                    "ceiling": ceiling(),
                    "redis": redis_rows,
                },
                indent=2,
            )
        )
        return
    print("Conservative: no free grant (Students eligibility undocumented).")
    print(
        f"{'scenario':<15}{'API h':>8}{'ML h':>8}{'conservative $':>16}{'(with grant $)':>16}"
    )
    for name, r in rows.items():
        print(
            f"{name:<15}{r['api_hours']:>8}{r['ml_hours']:>8}"
            f"{r['total_without_grant']:>16.2f}{r['total_with_grant']:>16.2f}"
        )
    c = ceiling()
    print(
        f"\nCompute bounded by the app's limits (estimate, no grant, not a spending cap): ML "
        f"{c['ml_budget_hours']} h at budget ${c['ml_at_budget']:.2f} + API alongside "
        f"${c['api_while_ml_runs']:.2f} + sweeps ${c['sweeps']:.2f} = ${c['capped_total']:.2f}"
    )
    print(
        f"Not capped by the app: API kept up around the clock by outside traffic "
        f"${c['api_always_on']:.2f}/month (alerts + pause procedure); for comparison, ML around "
        f"the clock without the budget ${c['ml_always_on_without_budget']:.2f}"
    )
    print(f"\n{'Upstash commands per month':<48}{'total':>10}{'of 500K':>9}")
    for name, r in redis_rows.items():
        print(f"{name:<48}{r['total']:>10,}{r['share_of_free']:>9.0%}")
    cap = live_ceiling_commands()
    print(
        f"Camera at its monthly allowance ({LIVE_BUDGET_S} s): {cap:,} commands "
        f"({cap / UPSTASH_FREE:.0%}), plus the fixed scaler polling {30 * 86_400 // KEDA_POLL_S:,}"
    )


if __name__ == "__main__":
    main()
