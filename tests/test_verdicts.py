"""Known-answer and boundary tests for the functions that decide H1 and H2 (audit finding 6),
written from the rule text in the decision log ("H1 decision rule", "H2 decision rule").

Values are chosen to be exact in floating point. Two control draws {1.0, 0.0} have mean 0.5
and sample variance 0.5, so with one seed SE = sqrt(0.5 / 2) = 0.5 and 2 SE = 1.0 exactly.

Usage:  python -m pytest tests/test_verdicts.py -v -s
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as h1
import channel_loss_structured as h2

BANKS = ["bank M1-A", "bank M1-B", "bank M1-C", "bank PMd-A", "bank PMd-B", "bank PMd-C"]
CONTROL_DRAWS = [1.0, 0.0]          # mean 0.5; with one seed, 2 SE = 1.0


# ----------------------------------------------------------------------------- H2
def h2_rows(structured_r2_by_decoder_bank):
    """Draw rows (zeroed mode, one seed) with the given structured R² per (decoder, bank)
    and the same-array control draws CONTROL_DRAWS: effect = 0.5 - structured R²."""
    rows = []
    for (decoder, bank), structured_r2 in structured_r2_by_decoder_bank.items():
        rows.append({"decoder": decoder, "seed": 0, "mode": "zeroed", "condition": bank,
                     "kind": "structured", "draw": 0, "r2": structured_r2})
        for index, r2 in enumerate(CONTROL_DRAWS):
            rows.append({"decoder": decoder, "seed": 0, "mode": "zeroed", "condition": bank,
                         "kind": "same_array", "draw": index, "r2": r2})
    return rows


def pattern(n_positive_banks_by_decoder):
    """Structured R² per (decoder, bank): the first n banks of a decoder get effect 1.5
    (> 2 SE = 1.0), the rest effect 0.0."""
    values = {}
    for decoder, n_positive in n_positive_banks_by_decoder.items():
        for index, bank in enumerate(BANKS):
            if index < n_positive:
                values[(decoder, bank)] = -1.0      # effect 0.5 - (-1.0) = 1.5
            else:
                values[(decoder, bank)] = 0.5       # effect 0.0
    return values


def test_h2_effect_exactly_at_two_se_is_not_positive():
    at_boundary = h2.bank_effects(h2_rows({("Wiener", "bank M1-A"): -0.5}), "zeroed", "same_array")[0]
    just_above = h2.bank_effects(h2_rows({("Wiener", "bank M1-A"): -0.5001}), "zeroed", "same_array")[0]
    print(f"\nat boundary: effect {at_boundary['effect']}, threshold {at_boundary['threshold']}, positive {at_boundary['positive']}")
    assert at_boundary["effect"] == 1.0 and at_boundary["threshold"] == 1.0
    assert at_boundary["positive"] is False
    assert just_above["positive"] is True


def test_h2_exactly_five_of_six_banks_counts_and_four_does_not():
    effects = h2.bank_effects(h2_rows(pattern({"Wiener": 5, "Kalman": 4})), "zeroed", "same_array")
    n_supporting, n_decoders = h2.count_supporting_decoders(effects)
    assert (n_supporting, n_decoders) == (1, 2)


def test_h2_verdict_supported_at_exactly_four_of_six_decoders(capsys):
    counts = {"Wiener": 5, "Kalman": 6, "GRU": 5, "GRU+dropout": 5, "Transformer": 4, "Transformer+dropout": 0}
    h2.print_h2_verdict(h2_rows(pattern(counts)))
    line = capsys.readouterr().out
    print(line)
    assert "H2 verdict" in line and ": supported (4/6" in line


def test_h2_verdict_not_supported_at_three_of_six_decoders(capsys):
    counts = {"Wiener": 5, "Kalman": 6, "GRU": 5, "GRU+dropout": 4, "Transformer": 4, "Transformer+dropout": 0}
    h2.print_h2_verdict(h2_rows(pattern(counts)))
    line = capsys.readouterr().out
    print(line)
    assert ": not supported (3/6" in line


# ----------------------------------------------------------------------------- H1
def h1_rows(clean, lossy):
    """Draw rows for one seed per decoder: clean R² and the 50%-zeroed R² per draw.
    clean: {decoder: R²}; lossy: {decoder: [R² per draw]}. Kalman is seed 0, as logged."""
    rows = []
    for decoder in clean:
        seed = 1
        if decoder == "Kalman":
            seed = 0
        rows.append({"decoder": decoder, "seed": seed, "mode": "zeroed", "loss_frac": 0.0, "draw": 0,
                     "r2": clean[decoder]})
        for index, r2 in enumerate(lossy[decoder]):
            rows.append({"decoder": decoder, "seed": seed, "mode": "zeroed", "loss_frac": h1.H1_LOSS_FRAC,
                         "draw": index, "r2": r2})
    return rows


# Kalman keeps 0.5 on both draws. A decoder whose kept fractions are [kalman + d1, kalman + d2]
# with paired differences {-0.5, -1.5} has mean difference -1.0 and 2 SE = 1.0 exactly.
KALMAN_LOSSY = [0.25, 0.25]
KALMAN_CLEAN = 0.5
# Cases where a part clearly holds: plain mean difference -2.5 (2 SE 1.0) is below -1.0;
# dropout mean difference 0.0 (2 SE 1.0) is above -1.0. Zero-variance differences would
# make 2 SE = 0 and put "0 > -0" exactly on the boundary, so each holding case has spread.
PLAIN_HOLDS = [-2.0, -3.0]
DROPOUT_HOLDS = [0.5, -0.5]


def h1_case(plain_differences, dropout_differences, plain_clean=1.0):
    """Rows where the plain decoders' paired kept-fraction differences from Kalman are
    plain_differences and the dropout decoders' are dropout_differences (clean R² 1.0 for
    the deep decoders unless plain_clean is given for the plain ones)."""
    clean = {"Kalman": KALMAN_CLEAN}
    lossy = {"Kalman": KALMAN_LOSSY}
    for decoder in h1.H1_PLAIN:
        clean[decoder] = plain_clean
        lossy[decoder] = [(0.5 + d) * plain_clean for d in plain_differences]
    for decoder in h1.H1_DROPOUT:
        clean[decoder] = 1.0
        lossy[decoder] = [0.5 + d for d in dropout_differences]
    return h1_rows(clean, lossy)


def test_h1_plain_part_fails_exactly_at_minus_two_se(capsys):
    comparisons = h1.compare_with_reference(h1_case([-0.5, -1.5], DROPOUT_HOLDS), "zeroed", "kept")
    gru = comparisons[0]
    print(f"\nGRU difference {gru['difference']}, threshold {gru['threshold']}")
    assert gru["difference"] == -1.0 and gru["threshold"] == 1.0
    h1.print_h1_verdict(h1_case([-0.5, -1.5], DROPOUT_HOLDS))
    line = capsys.readouterr().out
    assert "not supported" in line and "plain decoders clearly more fragile: False" in line
    assert "accurate when clean: True" in line and "not clearly more fragile: True" in line


def test_h1_dropout_part_fails_exactly_at_minus_two_se(capsys):
    h1.print_h1_verdict(h1_case(PLAIN_HOLDS, [-0.5, -1.5]))
    line = capsys.readouterr().out
    print(line)
    assert "dropout decoders not clearly more fragile: False" in line and "not supported" in line
    assert "accurate when clean: True" in line and "plain decoders clearly more fragile: True" in line


def test_h1_accuracy_part_fails_when_clean_r2_equals_kalman(capsys):
    h1.print_h1_verdict(h1_case(PLAIN_HOLDS, DROPOUT_HOLDS, plain_clean=KALMAN_CLEAN))
    line = capsys.readouterr().out
    print(line)
    assert "plain decoders clearly more accurate when clean: False" in line and "not supported" in line
    assert "plain decoders clearly more fragile: True" in line and "not clearly more fragile: True" in line


def test_h1_verdict_supported_when_all_three_parts_hold(capsys):
    h1.print_h1_verdict(h1_case(PLAIN_HOLDS, DROPOUT_HOLDS))
    line = capsys.readouterr().out
    print(line)
    assert ": supported (" in line
    assert "accurate when clean: True" in line and "more fragile: True" in line and "not clearly more fragile: True" in line
