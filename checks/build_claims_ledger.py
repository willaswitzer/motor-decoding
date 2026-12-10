"""Generate docs/claims-ledger.md (do not edit the ledger by hand).

Sources: the latest claims spec (docs/specs/phase1-claims-wording-vN.md, highest N; marked as a draft if its header says DRAFT),
every earlier claims version, the protocol specs in docs/specs/, the decision log, and git.
For each claim bullet ("- **Heading:** …") of the latest claims spec:
  - claim: the bullet's first quoted passage (else its opening), shortened;
  - first stated: the earliest claims version containing the same heading, the decision-log
    entry that cites that version (its date and line) and the commit that added that file;
  - protocol spec: the spec file named for the claim in STATUS (with its SHA-256);
  - latest finding: the last decision-log "Finding" heading naming the claim's key (H1, H2…),
    excluding post hoc sensitivity findings (so it points at the verdict);
  - evidence: every backticked results/ or checks/ path in the bullet that exists.
STATUS is the only judgment input: each heading's status class (pre-registered, amended,
pre-specified, descriptive, post hoc, scope) and spec file. A heading missing from STATUS
stops the build, so a new claim cannot enter the ledger unclassified.

Usage:  python checks/build_claims_ledger.py     # writes docs/claims-ledger.md
"""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SPECS = REPO / "docs" / "specs"
LOG = REPO / "docs" / "decision-log.md"
OUT = REPO / "docs" / "claims-ledger.md"

# heading -> (status, protocol spec file or None, finding key or None). Each claim row names the exact spec file it
# rests on (Willa, 2026-12-10), never "the newest version of a family": a later spec version (e.g. D-TC v2, which tests
# H1-W) must not change the spec cited by a claim that rests on an earlier one (D-TC v1's "not testable").
STATUS = {
    "H1": ("pre-registered hypothesis; on monkey M the rule was fixed after seeds 0–4 were seen; on C and T a pre-registered test (item 15)", "item15-replication-v1.md", "H1"),
    "Ranking": ("pre-specified (blocked-CV rule frozen before item 9; on C and T before their results)", "uncertainty-and-blocked-cv-v1.md", None),
    "H2": ("pre-registered; rule amended before any same-array result", None, "H2"),
    "Uncertainty": ("pre-specified (coverage gate; G3 added after G1/G2 were seen)", "uncertainty-and-blocked-cv-v1.md", None),
    "Everything": ("scope", None, None),
    "Known confound (addressed)": ("scope (addressed by blocked CV)", "uncertainty-and-blocked-cv-v1.md", None),
    "Kalman baseline": ("pre-specified (item 25 adoption rule fixed before running); interpretation hedged", None, None),
    "Absolute R² (primary, whole session, blocked CV; pooled CI, then per-fold range)": ("pre-specified", "uncertainty-and-blocked-cv-v1.md", None),
    "Offline only": ("scope", None, None),
    "Kalman's last place is an offline result": ("scope", None, None),
    "Imputed mode": ("scope", None, None),
    "Channel-dropout training": ("part of H1 (dropout part of the rule); clean-cost CIs post hoc", None, None),
    "Value over the template floor": ("template rule pre-specified (amended before results); margin CIs post hoc; 'mostly' is post hoc interpretation", None, None),
    "H3 (item 13)": ("pre-registered; protocol amended v1→v2 before results; interpretation rule recorded before results", "h3-per-area-protocol-v2.md", "H3"),
    "H6 (Experiment B)": ("pre-registered (README 2026-11-08); amended v1→v2 before results", "h6-delay-target-v2.md", "H6"),
    "Rate residuals in both per-area tests": ("scope", None, None),
    "Causality and the target": ("scope", None, None),
    "Duplicate units (known limit)": ("scope / known limit", None, None),
    "Experiment B, population dynamics (descriptive; no verdicts)": ("descriptive", "experiment-b-dynamics-v1.md", None),
    "Experiment B, latent model (descriptive)": ("descriptive (check corrected for an invalid baseline)", "experiment-b-dynamics-v1.md", None),
    "Experiment B, target decoding over time (descriptive)": ("descriptive", "experiment-b-dynamics-v1.md", None),
    "H8": ("pre-registered (README 2026-11-09); rule amended before any CCA", "h8-gru-latents-v1.md", "H8"),
    "Replication (item 15)": ("pre-registered (spec frozen before any C or T result); trial CIs and the T dropout sentence descriptive", "item15-replication-v1.md", None),
    "Experiment F, what the decoders learned (descriptive; no verdicts beyond H8)": ("descriptive (F1, F3 under spec v1; F2 under spec v2 after a spec defect)", "experiment-f-interpretability-v2.md", None),
    "Robustness group: shared limits (descriptive; read first)": ("scope", None, None),
    "Unit loss (relabel)": ("scope (wording)", None, None),
    "Retraining on surviving units (descriptive)": ("descriptive", "channel-loss-retrain-v1.md", None),
    "Electrode-level loss (item 16, descriptive)": ("descriptive; the interval reading at 50% is post hoc (chosen after results)", "electrode-loss-v1.md", None),
    "Channel corruptions (item 17, descriptive)": ("descriptive (deciding interval fixed before running); the mean-shift reading is post hoc", "channel-corruption-v1.md", None),
    "Channel-dropout rate and corruption-augmented training (item 12, descriptive)": ("descriptive (deciding intervals fixed before running)", "dropout-sweep-v1.md", None),
    "Retraining replication on monkeys C and T (descriptive)": ("descriptive (replication criterion fixed before any result); M's recomputation post hoc", "replication-retrain-v1.md", None),
    "Impulse response: dropout and integration of past input (descriptive)": ("pre-specified prediction (not an H), not supported; tail and mechanism readings post hoc", "impulse-response-v1.md", None),
    "Dropout mechanism: spread of reliance across units (descriptive)": ("pre-specified prediction (not an H), supported; dead-weighted link post hoc", "dropout-mechanism-v1.md", None),
    "Output lag, hold jitter and gain (items 22, 23, 37; descriptive)": ("descriptive", "output-behavior-v1.md", None),
    "Random-target sessions (item 28, descriptive)": ("descriptive; 'beats task structure (iii)' uninformative there (spec shortfall: the fair template is empty)", "item28-random-target-v3.md", None),
    "H4 (Experiment E)": ("pre-registered (README wording); decision rule frozen before any cross-day result (spec v3 corrected the aligned arm before scoring); medians and the 2015-05-12 exclusion post hoc", "experiment-e-drift-v3.md", "H4"),
    "H5 (Experiment E)": ("pre-registered (README wording); decision rule frozen before any cross-day result (spec v3 corrected the aligned arm before scoring); re-centering control post hoc", "experiment-e-drift-v3.md", "H5"),
    "H4 on monkey C (Experiment E-C, replication)": ("pre-registered replication (spec experiment-e-c-v1 frozen before any C cross-day result; E's rule unchanged); medians pre-declared descriptive; deviation 1 (rebuild check)", "experiment-e-c-v1.md", None),
    "H5 on monkey C (Experiment E-C; its own verdict, not a replication)": ("pre-registered (own verdict on C; spec frozen before any C cross-day result); 13-trial cap and Procrustes descriptive; re-centering post hoc in E; deviation 1 (rebuild check)", "experiment-e-c-v1.md", None),
    "Experiment E-C, limitations (read with both E-C bullets)": ("scope", None, None),
    "Published results, for context (scope)": ("scope (literature comparison)", None, None),
    "FALCON M2 P-F1 (benchmark; drift arms)": ("pre-registered prediction (spec frozen before training; outside H1–H8, dated README amendment); test verdict by the frozen rule, no intervals; local paired check pre-specified", "falcon-m2-v4.md", None),
    "FALCON M2 arm (d), stretch arm (descriptive; not part of P-F1)": ("descriptive (pre-registered in spec v3 before any test score; ladder on held-in data only); leaderboard context only", "falcon-m2-v4.md", None),
    "MLP control: nonlinearity vs recurrence (item 10, descriptive)": ("descriptive comparison with a reading fixed before training", "mlp-control-v1.md", None),
    "H7 (Experiment C)": ("pre-registered (README 2026-11-09) with qualifiers fixed before any neural analysis; descriptive facts and post hoc paired comparisons stated with it", "h7-area2-v1.md", "H7"),
    # Experiment J's spec lives in closed-loop-sim (docs/specs/experiment-j-v1.md, frozen c980ef2), not here, so no family.
    "Experiment J, H11a (drift in closed loop; estimation only, no verdict)": ("estimation only, no verdict (no late-day encoding model qualified under the pre-registered rule, decided before any human session); simulated neural activity", None, None),
    "Experiment J, H11b (offline R² vs closed loop; estimation only, no verdict)": ("estimation only, no verdict; simulated neural activity", None, None),
    "Experiment J, limitations (read with both J bullets)": ("scope", None, None),
    # Experiment J-S's spec also lives in closed-loop-sim (docs/specs/experiment-js-v2.md, frozen 56cb8d3bd028), so no family.
    "Experiment J-S, recording day × model structure (offline decomposition of J limitation (8); estimation only, no verdict)": ("estimation only, no verdict (spec v1 frozen before any J-S outcome; v2's K1 tolerance set after the K1 diagnosis, before any new fit or outcome); offline; simulated neural activity; Monte-Carlo check failed at R = 80", None, None),
    "H1 on threshold crossings (Experiment D-TC; not testable)": ("pre-registered replication of H1 (spec frozen before any D-TC decoding); not testable under the frozen floor, so no rule applied; clean R² descriptive", "dtc-h1-threshold-crossings-v1.md", None),
    "H1-W, H1 with a Wiener reference, on threshold crossings (Experiment D-TC v2; supported on Run1)": ("pre-registered (spec v2 frozen before any channel-loss number on these data; designed after v1's floor failure, reference chosen using v1's clean scores, disclosed); supported on Run1; Run2 descriptive, never deciding", "dtc-h1-threshold-crossings-v2.md", None),
}


# Protocol specs frozen with no claim yet (Willa, 2026-12-08): listed below the claims table, with the sha256
# and the decision-log entry that froze them, until a claims version adds their results.
FROZEN_WITHOUT_CLAIM = {
}
# experiment-e-c-v1.md left this list when claims v23 added its results (2026-12-09); dtc-h1-threshold-crossings-v2.md
# left it when claims v26 added H1-W (2026-12-10).


def frozen_without_claim_rows(headings, lines):
    """One line per spec in FROZEN_WITHOUT_CLAIM: file, sha256, and the decision-log entry that froze it (the
    first entry with "frozen" in its heading whose body cites the spec with its current sha256)."""
    out = []
    for name, label in FROZEN_WITHOUT_CLAIM.items():
        path = SPECS / name
        if not path.exists():
            raise SystemExit(f"FROZEN_WITHOUT_CLAIM names a missing spec: {name}")
        citation = f"`docs/specs/{name}` (sha256 {sha(path)}"
        freeze_line = None
        for k, (number, heading) in enumerate(headings):
            if freeze_line is not None or "frozen" not in heading.lower():
                continue
            end = len(lines)
            if k + 1 < len(headings):
                end = headings[k + 1][0] - 1
            for line in lines[number:end]:
                if citation in line:
                    freeze_line = number
                    break
        if freeze_line is None:
            raise SystemExit(f"no decision-log freeze entry cites {name} with sha256 {sha(path)}")
        out.append(f"- `{name}` (sha256 {sha(path)}): {label}. Frozen in DL:{freeze_line}.")
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def claims_versions():
    files = {int(m.group(1)): p for p in SPECS.glob("phase1-claims-wording-v*.md")
             if (m := re.search(r"-v(\d+)\.md$", p.name))}
    return dict(sorted(files.items()))


def bullets(path):
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"- \*\*(.+?):\*\*\s*(.*)", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def claim_spec(name):
    """The spec file a claim row names; it must exist (a missing file is an error, not a silent '—')."""
    path = SPECS / name
    if not path.is_file():
        raise SystemExit(f"STATUS names a missing spec file: {name}")
    return path


def log_entries():
    lines = LOG.read_text().splitlines()
    return [(n + 1, line) for n, line in enumerate(lines) if line.startswith("## ")], lines


def citing_entry(spec_name, headings, lines):
    """First decision-log entry whose body names spec_name."""
    for k, (n, heading) in enumerate(headings):
        end = headings[k + 1][0] - 1 if k + 1 < len(headings) else len(lines)
        if any(spec_name in line for line in lines[n:end]):
            return n, heading
    return None, None


def added_commit(path):
    out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h", "--", str(path.relative_to(REPO))],
                         cwd=REPO, capture_output=True, text=True).stdout.split()
    return out[-1] if out else "uncommitted"


def short_claim(text):
    quoted = re.search(r"\"(.+?)\"", text)
    claim = quoted.group(1) if quoted else text
    claim = claim.replace("|", "/")
    return claim if len(claim) <= 260 else claim[:257].rsplit(" ", 1)[0] + " …"


def build():
    versions = claims_versions()
    latest_n, latest = max(versions), versions[max(versions)]
    current = bullets(latest)
    missing = [h for h in current if h not in STATUS]
    if missing:
        raise SystemExit(f"unclassified claims in {latest.name}: {missing}; add them to STATUS")
    headings, lines = log_entries()
    rows = []
    for i, (heading, text) in enumerate(current.items(), start=1):
        status, family, key = STATUS[heading]                 # family: the claim's spec file name
        first_n = min(n for n, p in versions.items() if heading in bullets(p))
        first_file = versions[first_n]
        line_no, entry = citing_entry(first_file.name, headings, lines)
        date = re.match(r"## (\d{4}-\d{2}-\d{2})", entry).group(1) if entry else "?"
        spec = claim_spec(family) if family else None
        finding = ""
        if key:
            hits = [(n, h) for n, h in headings if "Finding" in h and re.search(rf"\b{key}\b", h)
                    and "POST HOC" not in h.upper()]                     # the verdict, not a sensitivity check
            if hits:
                finding = f"DL:{hits[-1][0]}"
        evidence = sorted({p for p in re.findall(r"`([^`]+)`", text)
                           if p.startswith(("results/", "checks/")) and (REPO / p).exists()})
        rows.append(f"| {i} | **{heading}**: {short_claim(text)} | {status} | {date} (v{first_n}, DL:{line_no}) | "
                    f"{added_commit(first_file)} | {f'`{spec.name}` ({sha(spec)})' if spec else '—'} | {finding or '—'} | "
                    f"{', '.join(f'`{p}`' for p in evidence) or '—'} |")
    header = [
        "# Claims ledger",
        "",
        f"GENERATED by `checks/build_claims_ledger.py` from `docs/specs/{latest.name}` (sha256 {sha(latest)})"
        + (" — a DRAFT claims version, not yet frozen; the latest frozen wording is the version before it" if "DRAFT" in latest.read_text().split("\n- **")[0] else "")
        + " — do not edit by hand; "
        "rerun the script after any new claims version. `tests/test_claims_ledger.py` fails if this file is older than the latest claims spec.",
        "",
        "An index, not a spec: the wording to use is in the claims spec. \"DL:n\" is a line in `docs/decision-log.md` (entries are only ever "
        "appended, so earlier line numbers are stable). Status: pre-registered = hypothesis and rule fixed before results; amended = rule "
        "changed after it was first fixed (before or after results, as stated); pre-specified = an analysis rule fixed before its result; "
        "descriptive / post hoc = no verdict; scope = a caveat on what the results mean.",
        "",
        "All results: offline, sorted units, one session each: day 0 of monkey M (DANDI 000688 version 0.250122.1735; cursor kinematics) for everything except H7, which uses monkey Han (DANDI 000127 version 0.220113.0359; hand kinematics), and H1 and the ranking, which are also tested on one session each of monkeys C and T (item 15; same DANDI version; cursor kinematics).",
        "",
        "| # | Claim (short; exact wording in the claims spec) | Status | First stated | Commit | Protocol spec (sha) | Latest finding | Evidence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    pending = frozen_without_claim_rows(headings, lines)
    if pending:
        rows = rows + ["", "**Frozen protocol specs with no claim yet** (no result; a claims version adds a row when one exists):", ""] + pending
    footer = ["", "**Not claimed:** GRU > transformer; anything about other days or monkeys; closed-loop performance; "
                  "\"bank loss doesn't matter\"; \"~0 clean cost\"; that the trained GRU's rotations are learned."]
    return "\n".join(header + rows + footer) + "\n"


if __name__ == "__main__":
    OUT.write_text(build())
    print(f"wrote {OUT}")
