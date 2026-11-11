"""Experiment D: robustness to random channel loss on day 0 (tests hypothesis 1).

H1 (pre-registered): deep decoders are more accurate on clean data but more fragile at 50%
random channel loss, unless they are trained with channel dropout.

Protocol
  - Decoders and settings are fixed at what Experiment A selected on validation (CONFIG).
    Two extra deep decoders are trained with channel dropout (per-chunk loss rate drawn
    from [0, TRAIN_DROPOUT]); everything else about them is identical.
  - Loss fractions LOSS_FRACS of the 100 units; N_DRAWS random unit subsets per fraction.
    The same subsets are used for every decoder and seed, so differences between decoders
    are not luck of the draw.
  - Two ways a lost channel can look at test time (no retraining in either):
      zeroed  : the channel reads zero spikes and the decoder isn't told (a silent failure)
      imputed : the dead channels are known and replaced with their training mean
                (the cheapest fix a deployed system could apply)
  - Scored on the test trials. Prediction starts WARMUP_BINS (10 s) before the first test
    bin so stateful decoders (Kalman, GRU) settle; that is far longer than their memory.
  - results.csv gets one row per decoder x seed x mode x fraction (R² averaged over the
    draws); every draw is also saved to results/channel_loss_random_draws.csv, which the figure is made from.

Trained deep models are cached in models/ so a rerun (e.g. --plot-only or after a crash)
doesn't retrain them.

Usage:  python experiments/channel_loss_random.py              # full run
        python experiments/channel_loss_random.py --quick      # 1 seed, 2 draws: smoke test
        python experiments/channel_loss_random.py --plot-only  # redraw from results/channel_loss_random_draws.csv
"""
import argparse
import csv
import json
import time

import numpy as np

from common import FIGURES, QUICK_DIR, ROOT, log_result, metrics, quick_path, split_trials, start_run, verdict_prefix
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth
import model_cache

SMOOTH_SD_BINS = 2.5
MIN_RATE_HZ = 0.5
LOSS_FRACS = [0.1, 0.25, 0.5, 0.75, 0.9]
N_DRAWS = 10
MODES = ["zeroed", "imputed"]
WARMUP_BINS = 500
TRAIN_DROPOUT = 0.5
# Seed 0 chose the deep decoders' sizes on validation, so it is never reported (frozen rule
# 9; decision log 2026-11-07). Wiener and Kalman are deterministic and get one fit.
REPORTED_SEEDS = [1, 2, 3, 4, 5]
DRAW_SEED = 1234

# selected in Experiment A on validation (see results.csv, experiment A)
CONFIG = {
    "Wiener": {"n_lags": 40, "alpha": 1e5},
    "Kalman": {"state": "pva", "lag": 2, "q_scale": 0.1, "r_shrink": 0.5},
    "GRU": {"hidden": 256},
    "Transformer": {"d_model": 64, "max_epochs": 100},
}
DECODERS = ["Wiener", "Kalman", "GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]
DRAWS_CSV = ROOT / "results" / "channel_loss_random_draws.csv"

# H1 decision rule (decision log, 2026-11-08). Accuracy part: both plain deep decoders'
# clean test R² exceeds Kalman's by more than SE_MULTIPLIER standard errors (over seeds).
# At H1_LOSS_FRAC random loss in H1_MODE, compare each deep decoder's kept fraction
# (lossy R² / clean R², per seed) with Kalman's, paired per draw. Plain part: both plain
# deep decoders below Kalman by more than SE_MULTIPLIER standard errors. Dropout part:
# both dropout decoders above Kalman minus SE_MULTIPLIER standard errors (not clearly
# worse). H1 is supported only if all three parts hold. Kalman is the PVA Kalman selected
# in Experiment A (CONFIG).
H1_MODE = "zeroed"
H1_LOSS_FRAC = 0.5
H1_REFERENCE = "Kalman"
H1_PLAIN = ["GRU", "Transformer"]
H1_DROPOUT = ["GRU+dropout", "Transformer+dropout"]
SE_MULTIPLIER = 2.0
H1_CSV = ROOT / "results" / "channel_loss_random_h1.csv"
MODELS = ROOT / "models"


INPUT_SPEC = {"smooth_sd_bins": SMOOTH_SD_BINS, "min_rate_hz": MIN_RATE_HZ}
TARGET_VARIABLES = ["vx", "vy"]


def target_spec(session):
    """The cache-key target spec: which variables, and when they are sampled in a bin.
    Bin-center models (cached before data.py recorded a label time) have no "label_time"
    field; every other regime is named explicitly, so a bin-center model can never load
    for a bin-end request."""
    spec = {"variables": TARGET_VARIABLES}
    label_time = session.get("label_time", "bin_center")
    if label_time != "bin_center":
        spec["label_time"] = label_time
    return spec


def deep_decoder(label, seed):
    """Untrained deep decoder for a label ("GRU", "GRU+dropout", "Transformer",
    "Transformer+dropout") at the Experiment A settings in CONFIG."""
    from decoders.rnn import GRUDecoder
    from decoders.transformer import TransformerDecoder

    base = label.split("+")[0]
    if label.endswith("+dropout"):
        unit_dropout = TRAIN_DROPOUT
    else:
        unit_dropout = 0.0
    if base == "GRU":
        return GRUDecoder(**CONFIG[base], unit_dropout=unit_dropout, seed=seed)
    else:
        return TransformerDecoder(**CONFIG[base], unit_dropout=unit_dropout, seed=seed)


def deep_cache_config(label, seed, keep, train, val, session):
    """The model-cache configuration (experiments/model_cache.py) of a deep decoder
    trained by this script; the cache migration builds configurations the same way."""
    session_dir = session["session"].split("_")[1]
    return model_cache.cache_config(deep_decoder(label, seed), INPUT_SPEC, target_spec(session),
                                    session_dir, keep, train, val)


def get_model(label, seed, X, y, train, val, session, keep):
    """
    A fitted decoder. Wiener and Kalman are refit (deterministic, seconds). Deep decoders
    come from the model cache, keyed by their full configuration including the kept
    units (keep: boolean mask over all units) and the train/val masks; a cache miss
    trains and caches a new model, and a mismatched stored configuration raises.
    """
    base = label.split("+")[0]
    if base == "Wiener":
        return WienerDecoder(**CONFIG["Wiener"]).fit(X, y, train)
    if base == "Kalman":
        return KalmanDecoder(**CONFIG["Kalman"]).fit(X, y, train, position=session["position"],
                                                    bin_size=session["bin_size"])
    config = deep_cache_config(label, seed, keep, train, val, session)

    def train_model():
        started = time.time()
        model = deep_decoder(label, seed).fit(X, y, train, val)
        print(f"    trained {label} seed {seed}: val R² {model.val_r2:.3f} ({time.time() - started:.0f} s)")
        return model

    model, path, trained = model_cache.get_or_train(label, config, train_model, MODELS)
    return model


def run(session, quick=False):
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], MIN_RATE_HZ)
    X = causal_gaussian_smooth(session["spikes"][:, keep], SMOOTH_SD_BINS)
    N = X.shape[1]
    print(f"{session['session']}: {N} units | test bins {test.sum()}")

    seeds = REPORTED_SEEDS
    n_draws = N_DRAWS
    if quick:
        seeds = REPORTED_SEEDS[:1]
        n_draws = 2
    rng = np.random.default_rng(DRAW_SEED)
    draws = {}                                # loss fraction -> list of unit-index draws
    for p in LOSS_FRACS:
        draws[p] = []
        for _ in range(n_draws):
            draws[p].append(rng.choice(N, size=int(round(p * N)), replace=False))

    s0 = max(0, np.flatnonzero(test)[0] - WARMUP_BINS)
    Xs, ys, ts = X[s0:], y[s0:], test[s0:]
    x_mean = X[train].mean(0)

    rows = []
    for label in DECODERS:
        t_label = time.time()
        model_seeds = seeds
        if label in ("Wiener", "Kalman"):
            model_seeds = [0]                 # deterministic decoders: one fit
        for seed in model_seeds:
            m = get_model(label, seed, X, y, train, val, session, keep)
            for mode in MODES:
                for p in [0.0] + LOSS_FRACS:
                    if p == 0.0 and mode == "imputed":
                        continue
                    r2s = []
                    lost_sets = [np.array([], int)]   # clean: nothing lost
                    if p > 0:
                        lost_sets = draws[p]
                    for d in lost_sets:
                        Xd = Xs.copy()
                        if mode == "zeroed":
                            Xd[:, d] = 0.0
                        else:
                            Xd[:, d] = x_mean[d]
                        r2s.append(metrics(ys[ts], m.predict(Xd, rows=ts))["r2"])
                    modes_out = [mode]
                    if p == 0.0:
                        modes_out = MODES                 # clean counts for both modes
                    for mo in modes_out:
                        for k, r in enumerate(r2s):
                            rows.append({"decoder": label, "seed": seed, "mode": mo,
                                         "loss_frac": p, "draw": k, "r2": r})
                        log_result({"experiment": "channel_loss_random", "session": session["session"],
                                    "decoder": label, "condition": f"{mo}_loss{p:.2f}",
                                    "seed": seed, "split": "test", "r2": round(float(np.mean(r2s)), 4),
                                    "params": json.dumps({"n_draws": len(r2s),
                                                          "r2_sd_over_draws": round(float(np.std(r2s)), 4),
                                                          "train_dropout": TRAIN_DROPOUT if "+dropout" in label else 0.0})})
        print(f"  {label:20s} done ({time.time() - t_label:.0f} s)")

    with open(DRAWS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    plot_figure(rows, session["session"])
    return rows


def _table(rows):
    """{(decoder, mode, p): array of R² over seeds x draws}"""
    out = {}
    for r in rows:
        out.setdefault((r["decoder"], r["mode"], float(r["loss_frac"])), []).append(float(r["r2"]))
    return {k: np.array(v) for k, v in out.items()}


def summarize(rows):
    T = _table(rows)
    print("\n  test R² (mean over seeds x draws); 'kept' = R² at 50% loss / clean R²")
    print(f"  {'decoder':20s} {'clean':>6s} | {'zeroed 50%':>10s} {'kept':>5s} | "
          f"{'imputed 50%':>11s} {'kept':>5s}")
    for dec in DECODERS:
        if (dec, "zeroed", 0.0) not in T:
            continue
        c = T[(dec, "zeroed", 0.0)].mean()
        z = T[(dec, "zeroed", 0.5)].mean()
        i = T[(dec, "imputed", 0.5)].mean()
        print(f"  {dec:20s} {c:6.3f} | {z:10.3f} {z / c:5.0%} | {i:11.3f} {i / c:5.0%}")

    # H1: paired comparisons with Kalman. Kept fraction in both modes, and the absolute
    # R² drop as a secondary view; only kept fraction in H1_MODE gets a verdict.
    all_comparisons = compare_clean_accuracy(rows)
    print("\n  clean test R² minus Kalman's (SE over seeds only)")
    for comparison in all_comparisons:
        print(f"  {comparison['decoder']:20s} {comparison['difference']:+7.3f} "
              f"(2 SE {comparison['threshold']:.3f}; {comparison['n_seeds']} seeds)")
    for mode in MODES:
        for measure in ["kept", "drop"]:
            comparisons = compare_with_reference(rows, mode, measure)
            print_comparisons(comparisons, mode, measure)
            all_comparisons += comparisons
    print_h1_verdict(rows)
    save_comparisons(all_comparisons, H1_CSV)


def measure_per_draw(rows, decoder, mode, measure):
    """
    {seed: array over draws} of one decoder's measure at H1_LOSS_FRAC.
    measure "kept": R² with the units lost / that seed's clean R².
    measure "drop": clean R² - R² with the units lost (absolute R² drop).
    rows: per-draw rows as in results/channel_loss_random_draws.csv (values may be strings).
    """
    clean_r2 = {}
    lossy_r2 = {}
    for row in rows:
        if row["decoder"] != decoder or row["mode"] != mode:
            continue
        seed = int(row["seed"])
        loss_frac = float(row["loss_frac"])
        if loss_frac == 0.0:
            clean_r2[seed] = float(row["r2"])
        elif abs(loss_frac - H1_LOSS_FRAC) < 1e-9:
            lossy_r2.setdefault(seed, []).append((int(row["draw"]), float(row["r2"])))

    per_seed = {}
    for seed in sorted(lossy_r2):
        # Order by draw index, so draw k of every decoder is the same unit subset.
        draws = sorted(lossy_r2[seed])
        values = []
        for draw_index, r2 in draws:
            if measure == "kept":
                values.append(r2 / clean_r2[seed])
            else:
                values.append(clean_r2[seed] - r2)
        per_seed[seed] = np.array(values)
    return per_seed


def compare_with_reference(rows, mode, measure):
    """
    Each deep decoder's measure minus Kalman's, paired per draw, with its standard error.
    Returns one dict per deep decoder: mode, measure, decoder, n_seeds, n_draws,
    difference, se, threshold (SE_MULTIPLIER x se).

    For seed s and draw k: diff(s, k) = measure(decoder, s, k) - measure(Kalman, k); the
    same 10 unit subsets are used for every decoder, so pairing by draw cancels the
    difficulty of a draw that is shared by both. d_s = mean over draws of diff(s, k).
    difference = mean of d_s over seeds.
    SE = sqrt(var_draws / n_draws + var_seeds(d_s) / n_seeds), where var_draws is the
    sample variance of diff(s, k) over draws, averaged over seeds. Draws are shared across
    seeds, so averaging over seeds does not shrink the draw term.
    """
    reference_per_seed = measure_per_draw(rows, H1_REFERENCE, mode, measure)
    # Kalman is deterministic: one fit, whatever its seed label.
    reference = list(reference_per_seed.values())[0]

    comparisons = []
    for decoder in H1_PLAIN + H1_DROPOUT:
        per_seed = measure_per_draw(rows, decoder, mode, measure)
        if len(per_seed) == 0:
            continue
        seed_differences = []
        draw_variances = []
        for seed in sorted(per_seed):
            paired = per_seed[seed] - reference
            seed_differences.append(paired.mean())
            draw_variances.append(paired.var(ddof=1))
        n_seeds = len(seed_differences)
        n_draws = len(reference)
        var_draws = float(np.mean(draw_variances))
        if n_seeds > 1:
            var_seeds = float(np.var(seed_differences, ddof=1))
        else:
            var_seeds = 0.0
        difference = float(np.mean(seed_differences))
        se = float(np.sqrt(var_draws / n_draws + var_seeds / n_seeds))
        comparisons.append({"mode": mode, "measure": measure, "decoder": decoder,
                            "n_seeds": n_seeds, "n_draws": n_draws,
                            "difference": round(difference, 4), "se": round(se, 4),
                            "threshold": round(SE_MULTIPLIER * se, 4)})
    return comparisons


def print_comparisons(comparisons, mode, measure):
    """One line per deep decoder: difference from Kalman and its 2 SE threshold."""
    if measure == "kept":
        meaning = "kept fraction minus Kalman's; negative = keeps less (more fragile)"
    else:
        meaning = "absolute R² drop minus Kalman's; positive = drops more"
    print(f"\n  {mode}, {int(H1_LOSS_FRAC * 100)}% loss, {meaning}")
    for comparison in comparisons:
        print(f"  {comparison['decoder']:20s} {comparison['difference']:+7.3f} "
              f"(2 SE {comparison['threshold']:.3f}; {comparison['n_seeds']} seeds x "
              f"{comparison['n_draws']} draws)")


def compare_clean_accuracy(rows):
    """
    Each plain deep decoder's clean test R² minus Kalman's.
    Returns one dict per H1_PLAIN decoder: decoder, n_seeds, difference, se, threshold.
    d_s = clean R²(decoder, seed s) - clean R²(Kalman); Kalman is deterministic (one fit).
    SE = sqrt(var_seeds(d_s) / n_seeds): seeds only, not test-trial sampling (the
    trial-level bootstrap, backlog item 11, is the fuller check).
    """
    clean_r2 = {}
    for row in rows:
        if row["mode"] == "zeroed" and float(row["loss_frac"]) == 0.0:
            clean_r2.setdefault(row["decoder"], {})[int(row["seed"])] = float(row["r2"])
    reference = list(clean_r2[H1_REFERENCE].values())[0]

    comparisons = []
    for decoder in H1_PLAIN:
        seed_differences = []
        for seed in sorted(clean_r2[decoder]):
            seed_differences.append(clean_r2[decoder][seed] - reference)
        n_seeds = len(seed_differences)
        if n_seeds > 1:
            se = float(np.sqrt(np.var(seed_differences, ddof=1) / n_seeds))
        else:
            se = 0.0
        comparisons.append({"mode": "clean", "measure": "r2", "decoder": decoder,
                            "n_seeds": n_seeds, "n_draws": 1,
                            "difference": round(float(np.mean(seed_differences)), 4),
                            "se": round(se, 4), "threshold": round(SE_MULTIPLIER * se, 4)})
    return comparisons


def print_h1_verdict(rows):
    """
    The H1 verdict (decision log, 2026-11-08). Accuracy part: every H1_PLAIN decoder's
    clean R² minus Kalman's > 2 SE. Plain part (H1_MODE, kept fraction): every H1_PLAIN
    decoder's difference < -2 SE. Dropout part: every H1_DROPOUT decoder's difference
    > -2 SE. Supported only if all three parts hold.
    """
    accuracy_holds = True
    for comparison in compare_clean_accuracy(rows):
        if not comparison["difference"] > comparison["threshold"]:
            accuracy_holds = False

    comparisons = compare_with_reference(rows, H1_MODE, "kept")
    by_decoder = {}
    for comparison in comparisons:
        by_decoder[comparison["decoder"]] = comparison
    for decoder in H1_PLAIN + H1_DROPOUT:
        if decoder not in by_decoder:
            raise ValueError(f"no {decoder} rows in {H1_MODE} mode: cannot compute the H1 verdict")

    plain_holds = True
    for decoder in H1_PLAIN:
        if not by_decoder[decoder]["difference"] < -by_decoder[decoder]["threshold"]:
            plain_holds = False
    dropout_holds = True
    for decoder in H1_DROPOUT:
        if not by_decoder[decoder]["difference"] > -by_decoder[decoder]["threshold"]:
            dropout_holds = False

    if accuracy_holds and plain_holds and dropout_holds:
        verdict = "supported"
    else:
        verdict = "not supported"
    print(f"  {verdict_prefix()}H1 verdict (vs {H1_REFERENCE}; {H1_MODE}, {int(H1_LOSS_FRAC * 100)}% loss, kept fraction): "
          f"{verdict} (plain decoders clearly more accurate when clean: {accuracy_holds}; "
          f"plain decoders clearly more fragile: {plain_holds}; "
          f"dropout decoders not clearly more fragile: {dropout_holds})")


def save_comparisons(comparisons, path):
    """Write compare_with_reference output (one row per mode x measure x decoder) to a CSV."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    print(f"  H1 comparisons saved to {path}")


def plot_figure(rows, session_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    T = _table(rows)
    style = {"Wiener": ("#2a6fdb", "-"), "Kalman": ("#d9822b", "-"),
             "GRU": ("#2f9e6e", "-"), "GRU+dropout": ("#2f9e6e", "--"),
             "Transformer": ("#8a4fbf", "-"), "Transformer+dropout": ("#8a4fbf", "--")}
    ps = [0.0] + LOSS_FRACS
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    lo = 0.0
    for ax, mode in zip(axes, MODES):
        for dec in DECODERS:
            if (dec, mode, 0.0) not in T:
                continue
            mean = np.array([T[(dec, mode, p)].mean() for p in ps])
            q1 = np.array([np.percentile(T[(dec, mode, p)], 10) for p in ps])
            q9 = np.array([np.percentile(T[(dec, mode, p)], 90) for p in ps])
            c, ls = style[dec]
            ax.plot(np.array(ps) * 100, mean, color=c, ls=ls, lw=1.6, marker="o", ms=3, label=dec)
            ax.fill_between(np.array(ps) * 100, q1, q9, color=c, alpha=0.12, lw=0)
            lo = min(lo, mean.min())
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title({"zeroed": "dead channels read zero (decoder not told)",
                      "imputed": "dead channels known, filled with training mean"}[mode],
                     fontsize=10)
        ax.set_xlabel("units lost (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("test R² (velocity)")
    axes[0].set_ylim(max(lo - 0.05, -1.0), 0.9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=len(l))
    fig.suptitle(f"Experiment D: random channel loss, {session_name.split('_')[1]} "
                 f"(bands: 10th-90th percentile over seeds x draws)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = FIGURES / "channel_loss_random.png"
    fig.savefig(out, dpi=160)
    print(f"  figure saved to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run on a dirty tree (quick checks only); rows carry -dirty")
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 draws: check it runs")
    ap.add_argument("--plot-only", action="store_true", help="redraw from results/channel_loss_random_draws.csv")
    args = ap.parse_args()
    if args.plot_only:
        with open(DRAWS_CSV) as f:
            rows = list(csv.DictReader(f))
        summarize(rows)
        from data import get_session, list_sessions
        plot_figure(rows, get_session(list_sessions().path[args.session])["session"])
    else:
        from data import get_session, list_sessions
        # A smoke test writes nothing into results.csv, results/ or figures/.
        if args.quick:
            DRAWS_CSV = quick_path(DRAWS_CSV)
            H1_CSV = quick_path(H1_CSV)
            FIGURES = QUICK_DIR
            MODELS = QUICK_DIR / "models"
        start_run([DRAWS_CSV, H1_CSV, FIGURES / "channel_loss_random.png"], allow_dirty=args.allow_dirty, quick=args.quick)
        run(get_session(list_sessions().path[args.session]), quick=args.quick)
