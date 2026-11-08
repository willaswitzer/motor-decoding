# Spec files

Long definitions that a decision-log entry fixes in writing (formulas, protocols, decision rules) live here, so each entry's fields stay at one to three sentences (research-standards §4).

- **Frozen once cited.** An entry cites a spec as `docs/specs/<name>-vN.md` (sha256 <first 12+ hex of its SHA-256>). `checks/decision_log_format.py` fails if the file's hash no longer matches.
- **A change is a new version, never an edit:** add `<name>-v(N+1).md` and a new decision-log entry that cites it and names the version it replaces.
- File names are versioned (`-vN.md`); the lint fails on an unversioned citation.
