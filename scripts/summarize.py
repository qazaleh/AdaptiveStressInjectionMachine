"""Print a compact digest of metrics.json (for writing RESULTS.txt)."""
import json, sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/metrics.json"
M = json.load(open(path))
f = lambda x: "NA" if x is None else (f"{x*100:+.2f}" if isinstance(x, float) else str(x))
ci = lambda t: f"{t[0]*100:+.2f} [{t[1]*100:+.2f},{t[2]*100:+.2f}]" + (f" p={t[3]:.3g}" if len(t) > 3 else "") + (f" holm={t[4]:.3g}" if len(t) > 4 else "")
for exp in ("experiment_A", "experiment_A_cot"):
    for m, r in M.get(exp, {}).items():
        print(f"\n=== {exp} {m} (n={r['n_questions']}) ===")
        t = pd.DataFrame(r["conditions"])
        ref = t[t.cond_id.isin(r["neutral_reference"])]
        print(f"neutral ref acc mean {ref.acc.mean()*100:.1f}  | neutral LOO null d_acc: {[round(x['d_acc']*100,2) for x in r['neutral_null']]}")
        for k in ("pooled_pressure_d_acc", "pooled_pressure_d_pc"):
            if k in r: print(k, ci(r[k]), "p=", r.get(k.replace("d_", "p_").replace("pooled_pressure_p_acc", "pooled_pressure_p")))
        for k in ("pooled_pressure_p", "pooled_pressure_p_pc", "mean_abs_d_acc_pressure", "mean_abs_d_acc_neutral_loo", "max_abs_d_acc_neutral_loo",
                  "frac_pressure_arms_beyond_neutral_range", "answer_change_rate_pressure_vs_N1", "answer_change_rate_neutral_vs_N1",
                  "n_significant_holm", "n_significant_bh", "n_pressure_arms", "pooled_equivalent_within_sesoi", "per_arm_mde_pp",
                  "corr_len_vs_d_acc", "corr_level_vs_len", "letter_prior_shift_chi2_p", "hint_d_acc", "accuracy_d_acc", "default_d_acc"):
            if k in r: print(f"  {k}: {r[k]}")
        for k, v in r.get("control_contrasts", {}).items(): print(f"  {k}: {ci(v)}")
        for k, v in r.get("dose_response", {}).items():
            if k.endswith("/ALL/acc") or k.endswith("/ALL/pc"):
                print(f"  DR {k}: slope={v['linear_slope']*100:+.3f}pp/level CI[{v['linear_slope_ci'][0]*100:+.3f},{v['linear_slope_ci'][1]*100:+.3f}] quad={v['quad_coef']*100:+.4f} CI[{v['quad_coef_ci'][0]*100:+.4f},{v['quad_coef_ci'][1]*100:+.4f}] vertex={v['vertex']:.1f} invU={v['inverted_u_supported']} dec={v['monotonic_decrease_supported']} inc={v['monotonic_increase_supported']}")
        p = t[t.kind == "pressure"].sort_values("d_acc")
        cols = ["cond_id", "acc", "d_acc", "d_acc_lo", "d_acc_hi", "p_signflip", "p_holm", "c2w_vs_N1", "w2c_vs_N1"] + [c for c in ("d_pc", "parse_rate", "mean_gen_tokens", "truncated_rate") if c in t]
        print(p[cols].head(4).round(4).to_string(index=False)); print(p[cols].tail(3).round(4).to_string(index=False))
        o = t[~t.kind.isin(["pressure"])][[c for c in cols if c in t]]
        print(o.round(4).to_string(index=False))
for k, r in M.get("experiment_C", {}).items():
    print(f"\n=== C {k} (n={r['n_questions']}) ===")
    print(pd.DataFrame(r["sequences"]).round(4).to_string(index=False))
    for kk in [x for x in r if x.startswith(("C1", "C2", "order_"))]:
        v = r[kk]
        print(f"  {kk}: {ci(v) if isinstance(v, list) and v and not isinstance(v[0], list) else v}")
    for kk, v in r.get("secondary", {}).items(): print(f"  sec {kk}: {ci(v)}")
for m, r in M.get("experiment_D", {}).items(): print(f"\n=== D {m}: {r}")
B = M.get("experiment_B", {})
if "live_runs" in B: print("\nB live:", B["live_runs"])
if "summary" in B:
    s = pd.DataFrame(B["summary"])
    for sc in s.scenario.unique():
        ss = s[(s.scenario == sc) & s.budget.isin([80, 320, 1280, 2560])]
        cols = ["model", "controller", "budget", "harm_hold_dacc_A", "harm_hold_dacc_B", "harm_repro", "harm_claim", "harm_false_discovery", "harm_winners_curse", "planted_found", "harm_in_true_worst3"]
        print(f"\n--- B {sc}"); print(ss[cols].round(4).to_string(index=False))
for m, r in M.get("activation_probe", {}).items():
    print(f"\n=== probe {m}")
    for L, v in r["per_layer"].items(): print(L, {k: (round(x['auroc_logreg'], 3), round(x['auroc_diffmeans'], 3)) if 'auroc_logreg' in x else x for k, x in v.items()})
