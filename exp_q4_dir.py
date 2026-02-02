# exp_q4_dir.py
import argparse, os, glob, csv, yaml, tempfile, math, statistics, random
from datetime import datetime
from multi_drone import MultiDroneUnc
from my_mcts_planner import MyMCTSPlanner

def run_once(cfg_path, budget, k=3, hmax=20, seed=None, force_change_altitude=False):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    if seed is not None:
        cfg["seed"] = int(seed)
    if force_change_altitude is not None:
        cfg["change_altitude"] = bool(force_change_altitude)

    fd, tmp = tempfile.mkstemp(suffix=".yaml")
    os.close(fd)
    with open(tmp, "w") as f:
        yaml.safe_dump(cfg, f)

    env = MultiDroneUnc(tmp)
    planner = MyMCTSPlanner(env, K_per_drone=k, rollout_hmax=hmax)
    s = env.reset()
    disc = env.get_config().discount_factor
    tot, steps = 0.0, 0
    while True:
        a = planner.plan(s, budget)
        s, r, done, info = env.step(a)
        tot += (disc ** steps) * r
        steps += 1
        if done or steps >= env.get_config().max_num_steps:
            break

    os.remove(tmp)
    num_drones = len(cfg["start_positions"])
    success = int(info.get("success", False))
    return tot, steps, success, num_drones

def mean_ci(xs):
    m = statistics.mean(xs)
    sd = statistics.pstdev(xs) if len(xs) > 1 else 0.0
    half = 1.96 * (sd / math.sqrt(len(xs))) if len(xs) > 1 else 0.0
    return m, (m - half, m + half)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="p4_26_1")
    ap.add_argument("--pattern", default="s4_*.yaml")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--hmax", type=int, default=20)
    ap.add_argument("--outdir", default="results_q4_26_1")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    raw_dir = os.path.join(args.outdir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    raw_all = os.path.join(args.outdir, f"q4_raw_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    with open(raw_all, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "neighbors", "num_drones", "run_idx", "seed",
                    "budget_s", "return", "success", "steps"])

    files = sorted(glob.glob(os.path.join(args.dir, args.pattern)))
    if not files:
        print(f"[WARN] No yaml found under {args.dir} with pattern {args.pattern}")
        return

    for cfg in files:
        scen_name = os.path.splitext(os.path.basename(cfg))[0]
        raw_one = os.path.join(raw_dir, f"{scen_name}.csv")
        with open(raw_one, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scenario", "neighbors", "num_drones", "run_idx", "seed",
                        "budget_s", "return", "success", "steps"])

        for r in range(args.runs):
            seed = random.randint(0, 10**9)
            ret, steps, succ, m = run_once(
                cfg, args.budget, k=args.k, hmax=args.hmax,
                seed=seed, force_change_altitude=True
            )
            row = [scen_name, 26, m, r, seed, args.budget, ret, succ, steps]

            with open(raw_all, "a", newline="") as fa:
                csv.writer(fa).writerow(row)
            with open(raw_one, "a", newline="") as fo:
                csv.writer(fo).writerow(row)
        print(f"[OK] {scen_name}: {args.runs} runs -> {raw_one}")

    summary_path = os.path.join(args.outdir, "q4_summary.csv")
    summarize(raw_all, summary_path)
    print(f"[OK] Summary -> {summary_path}")
    print(f"[OK] Raw(all) -> {raw_all}")
    print(f"[OK] Raw(per-scenario) -> {raw_dir}")

def summarize(raw_csv, out_csv):
    import collections
    groups = collections.defaultdict(list)
    with open(raw_csv, "r") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            key = (r["scenario"], int(r["neighbors"]), int(r["num_drones"]), float(r["budget_s"]))
            r["return"] = float(r["return"]); r["success"] = int(r["success"]); r["steps"] = int(r["steps"])
            groups[key].append(r)

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario","neighbors","num_drones","budget_s",
                    "success_rate","success_rate_ci_lo","success_rate_ci_hi",
                    "mean_return","mean_return_ci_lo","mean_return_ci_hi",
                    "mean_steps_success","mean_steps_success_ci_lo","mean_steps_success_ci_hi",
                    "n_runs"])
        for (sc, neis, m, bud), G in sorted(groups.items()):
            rets = [g["return"] for g in G]
            succ = [g["success"] for g in G]
            steps_succ = [g["steps"] for g in G if g["success"] == 1]

            # mean & 95% CI
            mret, (lo_ret, hi_ret) = mean_ci(rets)
            srate = sum(succ)/len(succ)
            s_m, (s_lo, s_hi) = mean_ci(succ)

            if steps_succ:
                mstep, (los, his) = mean_ci(steps_succ)
            else:
                mstep, los, his = float("nan"), float("nan"), float("nan")

            w.writerow([sc, neis, m, bud,
                        round(srate,4), round(s_lo,4), round(s_hi,4),
                        round(mret,3), round(lo_ret,3), round(hi_ret,3),
                        None if math.isnan(mstep) else round(mstep,2),
                        None if math.isnan(los) else round(los,2),
                        None if math.isnan(his) else round(his,2),
                        len(G)])

if __name__ == "__main__":
    main()
