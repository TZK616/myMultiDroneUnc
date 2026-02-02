# exp_q5.py
import argparse, csv, os, math, statistics, random
from datetime import datetime
from multi_drone import MultiDroneUnc
from my_mcts_planner import MyMCTSPlanner

def run_once(cfg, budget, k=3, hmax=20, seed=None):
    env = MultiDroneUnc(cfg)
    planner = MyMCTSPlanner(env, K_per_drone=k, rollout_hmax=hmax)
    s = env.reset()
    disc = env.get_config().discount_factor
    total = 0.0
    steps = 0
    while True:
        a = planner.plan(s, budget)
        s, r, done, info = env.step(a)
        total += (disc ** steps) * r
        steps += 1
        if done or steps >= env.get_config().max_num_steps:
            break
    return total, steps, bool(info.get("success", False))

def mean_ci(xs):
    m = statistics.mean(xs)
    sd = statistics.pstdev(xs) if len(xs) > 1 else 0.0
    half = 1.96 * (sd / math.sqrt(len(xs))) if len(xs) > 1 else 0.0
    return m, (m - half, m + half)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--hmax", type=int, default=20)
    args = ap.parse_args()

    out_raw = args.out or f"q5_raw_{os.path.basename(args.config).split('.')[0]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    os.makedirs(os.path.dirname(out_raw) or ".", exist_ok=True)

    # 写原始明细
    with open(out_raw, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario_file", "budget_s", "run_idx", "seed", "return", "success", "steps"])

    for b in args.budgets:
        for i in range(args.runs):
            seed = random.randint(0, 10**9)
            val, steps, succ = run_once(args.config, b, k=args.k, hmax=args.hmax, seed=seed)
            with open(out_raw, "a", newline="") as f:
                csv.writer(f).writerow([os.path.basename(args.config), b, i, seed, val, int(succ), steps])

    print(f"[OK] raw -> {out_raw}")

    out_sum = out_raw.replace(".csv", "_summary.csv")
    rows = []
    with open(out_raw, "r") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            rows.append({
                "budget_s": float(r["budget_s"]),
                "return": float(r["return"]),
                "success": int(r["success"]),
                "steps": int(r["steps"]),
            })

    budgets = sorted({r["budget_s"] for r in rows})
    with open(out_sum, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "budget_s",
            "success_rate", "success_rate_ci_lo", "success_rate_ci_hi",
            "mean_return", "mean_return_ci_lo", "mean_return_ci_hi",
            "mean_steps_success", "mean_steps_success_ci_lo", "mean_steps_success_ci_hi",
            "n_runs"
        ])
        for b in budgets:
            g = [r for r in rows if r["budget_s"] == b]
            rets = [r["return"] for r in g]
            succ = [r["success"] for r in g]
            steps_succ = [r["steps"] for r in g if r["success"] == 1]

            mret, (lo_ret, hi_ret) = mean_ci(rets)
            srate = sum(succ) / len(succ)
            smean, (slo, shi) = mean_ci(succ)

            if steps_succ:
                mstep, (los, his) = mean_ci(steps_succ)
            else:
                mstep, los, his = float("nan"), float("nan"), float("nan")

            w.writerow([
                b,
                round(srate, 4), round(slo, 4), round(shi, 4),
                round(mret, 3), round(lo_ret, 3), round(hi_ret, 3),
                None if math.isnan(mstep) else round(mstep, 2),
                None if math.isnan(los) else round(los, 2),
                None if math.isnan(his) else round(his, 2),
                len(g)
            ])

    print(f"[OK] summary -> {out_sum}")
