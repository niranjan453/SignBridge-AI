"""Conservative eligibility gate for supervised isolated-sign experiments."""
from __future__ import annotations

from collections import Counter, defaultdict


MIN_ELIGIBLE_CLASSES = 5
MIN_VIDEOS_PER_CLASS = 10
MIN_SPLIT_COUNTS = {"train": 6, "validation": 2, "test": 2}


def surface_unit(text: str) -> str:
    """Surface-form description only; it does not infer annotation semantics."""
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    if len(stripped.split()) == 1:
        return "single_token_surface"
    return "multiword_surface_unit_unknown"


def class_support(rows: list[dict]) -> list[dict]:
    """Count exact annotation strings; never claim these are sign classes."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row.get("text", "")].append(row)
    result = []
    for text, examples in sorted(groups.items(), key=lambda item: item[0]):
        split_counts = Counter(row.get("split", "unassigned") for row in examples)
        video_ids = {row.get("video_uid") for row in examples}
        source_groups = {row.get("video_group_id") for row in examples}
        verified = all(bool(row.get("isolated_sign_verified")) and row.get("verified_gloss") for row in examples)
        no_duplicates = (len(video_ids) == len(examples) and len(source_groups) == len(examples)
                         and all(not row.get("duplicate_group_id") for row in examples))
        support_ok = len(examples) >= MIN_VIDEOS_PER_CLASS and all(
            split_counts[split] >= needed for split, needed in MIN_SPLIT_COUNTS.items()
        )
        result.append({
            "candidate_annotation": text,
            "cohort_video_count": len(examples),
            "train_videos": split_counts["train"],
            "validation_videos": split_counts["validation"],
            "test_videos": split_counts["test"],
            "distinct_video_groups": len(source_groups),
            "isolated_sign_verified": verified,
            "no_known_duplicate_within_candidates": no_duplicates,
            "support_threshold_met": support_ok,
            "eligible_class": verified and no_duplicates and support_ok,
        })
    return result


def decide_training(class_rows: list[dict]) -> dict:
    eligible = [row for row in class_rows if row["eligible_class"]]
    passed = len(eligible) >= MIN_ELIGIBLE_CLASSES
    return {
        "decision": "GO" if passed else "NO_GO",
        "training_authorized_by_data_gate": passed,
        "eligible_class_count": len(eligible),
        "minimum_eligible_classes": MIN_ELIGIBLE_CLASSES,
        "minimum_videos_per_class": MIN_VIDEOS_PER_CLASS,
        "minimum_split_videos": MIN_SPLIT_COUNTS,
        "reason": "minimum verified class/support criteria met" if passed else
                  "fewer than five verified isolated-sign classes meet the support and fixed-split criteria",
    }
