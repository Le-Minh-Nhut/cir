# Blocked & Pending Items (`20261206_confirm_v4`)

| Job / Failure | Status | Missing Inputs / Exact Requirement | Needs GPU Later? |
|---|---|---|---|
| `j10_label_import` (F04,F17,F19,F21,F26) | `blocked_labels` | validated_labels_v3.json absent on disk (0/4,688 human blind ratings) | No (CPU recompute over 51 locked banks) |
| `j11_v05_train` (F04) | `blocked_dependency` | dependency_not_satisfied(j10_label_import:blocked_labels) | Optional (frozen feature banks already cached in J11) |
| `j14_weak_data_probes` (F09,F13,F21,F23,F24) | `blocked_labels` | PinPoint F13 descriptive metrics computed cleanly; direct F23/F09/F24/F21/F13 tests blocked awaiting direct human labels (regex-as-GT refused). | False |
