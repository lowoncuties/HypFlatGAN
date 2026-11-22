"""Record and verify the human adoption required before Milestone-4 launch."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.reporting import source_tree_hash

HUMAN_REVIEW_PLACEHOLDER = "HYPERGAN_HUMAN_REVIEW_PLACEHOLDER"
HRR002_NOTES_PLACEHOLDERS = (
    "<!-- HUMAN:",
    "NOT REVIEWED — HUMAN INPUT REQUIRED",
    HUMAN_REVIEW_PLACEHOLDER,
)

SCOPE_ADOPTION_SCHEMA = "hypergan-m4-scope-adoption-v2"
AMENDMENTS = {
    "0009-focused-first-publication-scope": Path(
        "protocols/amendments/0009-focused-first-publication-scope.md"
    ),
    "0011-focused-fastmri-replication-and-direct-core-launch": Path(
        "protocols/amendments/0011-focused-fastmri-replication-and-direct-core-launch.md"
    ),
}
SIMULATED_CT_WORDING = (
    "LoDoPaB-CT is simulated parallel-beam CT and is not acquisition-linked "
    "clinical low-dose CT or AAPM-equivalent."
)
HRR002_CHECKS = {
    "all_signs_checked": True,
    "all_factors_of_two_checked": True,
    "columnwise_z_k_convention_checked": True,
    "r_k_meaning_and_sign_checked": True,
    "equation7_factor_two_vs_prose_factor_four_addressed": True,
    "appendix_d_checked": True,
}
HRR002_SOURCE_HASH_SCOPE = ("src", "pyproject.toml", "uv.lock")
HRR002_IMPLEMENTATION_RELATIVE_PATH = Path("src/hyperjax/nn/poincare_hnnpp.py")


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _require_utc(value: str) -> str:
    if not value.endswith("Z"):
        raise ValueError("reviewed_at_utc must end in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError("reviewed_at_utc is not valid ISO-8601 UTC") from error
    if parsed.utcoffset() != timedelta(0):
        raise ValueError("reviewed_at_utc must be UTC")
    if parsed > datetime.now(timezone.utc) + timedelta(minutes=5):
        raise ValueError("reviewed_at_utc cannot be in the future")
    return value


def _verify_human_review(path: Path) -> dict[str, Any]:
    path = path.resolve()
    review = _load_json(path)
    required = {
        "schema": "hypergan-phase1-human-review-v1",
        "status": "COMPLETED",
        "human_review_attested": True,
        "effective_decision": "PHASE1_ACCEPTED_FOR_EXPANSION",
        "scope": "development_validation_only",
        "test_data_accessed": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": review.get(key)}
        for key, expected in required.items()
        if review.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            f"Phase-1 human review does not authorize expansion: {mismatches}"
        )
    reviewer = review.get("reviewer")
    if not isinstance(reviewer, dict) or not str(reviewer.get("identity", "")).strip():
        raise ValueError("Phase-1 human review lacks reviewer identity")
    return review


def _verify_hrr002(
    path: Path, *, hyperjax_root: Path | None = None
) -> dict[str, Any]:
    path = path.resolve()
    review = _load_json(path)
    required = {
        "schema": "hyperjax-hrr002-human-review-v1",
        "status": "COMPLETED",
        "issue": "HUMAN_REVIEW_REQUIRED-002",
        "independent_human_review_attested": True,
        "checked_equations": ["3", "4", "5", "6", "7", "Appendix D"],
        "conclusion": "LITERAL_EQUATIONS_MATCH_IMPLEMENTATION",
    }
    mismatches = {
        key: {"expected": expected, "actual": review.get(key)}
        for key, expected in required.items()
        if review.get(key) != expected
    }
    checks = review.get("checks")
    if not isinstance(checks, dict):
        mismatches["checks"] = {"expected": HRR002_CHECKS, "actual": checks}
    else:
        for key, expected in HRR002_CHECKS.items():
            if checks.get(key) != expected:
                mismatches[f"checks.{key}"] = {
                    "expected": expected,
                    "actual": checks.get(key),
                }
    if mismatches:
        raise ValueError(f"HRR-002 human review is incomplete: {mismatches}")
    reviewer = review.get("reviewer")
    if not isinstance(reviewer, dict) or not str(reviewer.get("identity", "")).strip():
        raise ValueError("HRR-002 review lacks reviewer identity")
    inputs = review.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("HRR-002 review lacks hash-bound inputs")
    notes_path = Path(str(inputs.get("notes_path", ""))).resolve()
    if notes_path.is_file():
        notes_text = notes_path.read_text(encoding="utf-8")
        present_markers = [
            marker for marker in HRR002_NOTES_PLACEHOLDERS if marker in notes_text
        ]
        if present_markers:
            raise ValueError(
                "HRR-002 notes contain unfilled human-review placeholders: "
                f"{present_markers}"
            )
    repository = Path(str(inputs.get("repository_path", ""))).resolve()
    if not repository.is_dir():
        raise ValueError("HRR-002 reviewed repository is missing")
    if inputs.get("source_tree_hash_scope") != list(HRR002_SOURCE_HASH_SCOPE):
        raise ValueError("HRR-002 review binds the wrong source-tree scope")
    expected_source_sha256 = str(inputs.get("source_tree_sha256", ""))
    actual_source_sha256 = source_tree_hash(repository, HRR002_SOURCE_HASH_SCOPE)
    if expected_source_sha256 != actual_source_sha256:
        raise ValueError("HRR-002 reviewed HyperJAX source tree changed")
    implementation = Path(str(inputs.get("implementation_path", ""))).resolve()
    expected_implementation = (
        repository / HRR002_IMPLEMENTATION_RELATIVE_PATH
    ).resolve()
    if implementation != expected_implementation:
        raise ValueError("HRR-002 review binds the wrong implementation file")
    if (
        not implementation.is_file()
        or sha256_file(implementation) != inputs.get("implementation_sha256")
    ):
        raise ValueError("HRR-002 reviewed implementation changed or is missing")
    if hyperjax_root is not None:
        runtime_source_sha256 = source_tree_hash(
            hyperjax_root.resolve(), HRR002_SOURCE_HASH_SCOPE
        )
        if runtime_source_sha256 != expected_source_sha256:
            raise ValueError(
                "HRR-002 reviewed source differs from the runtime HyperJAX source"
            )
    for prefix in ("paper", "notes", "issue"):
        source = Path(str(inputs.get(f"{prefix}_path", "")))
        digest = str(inputs.get(f"{prefix}_sha256", ""))
        if not source.is_file() or sha256_file(source) != digest:
            raise ValueError(f"HRR-002 input changed or is missing: {prefix}")
    return review


def record_scope_adoption(
    *,
    project: Path,
    human_review: Path,
    hrr002_review: Path,
    rationale_file: Path,
    output: Path,
    reviewer_identity: str,
    reviewer_role: str,
    reviewed_at_utc: str,
    amendment_0009_adopted: bool,
    amendment_0011_adopted: bool,
    lodopab_promoted_as_simulated_ct: bool,
    human_scope_review_attested: bool,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"scope-adoption output already exists: {output}")
    if not human_scope_review_attested:
        raise ValueError("explicit human scope-review attestation is required")
    if not amendment_0009_adopted:
        raise ValueError("amendment 0009 must be explicitly adopted")
    if not amendment_0011_adopted:
        raise ValueError("amendment 0011 must be explicitly adopted")
    if not lodopab_promoted_as_simulated_ct:
        raise ValueError("LoDoPaB may proceed only with simulated-CT promotion")
    reviewer_identity = reviewer_identity.strip()
    reviewer_role = reviewer_role.strip()
    if len(reviewer_identity) < 3 or len(reviewer_role) < 3:
        raise ValueError(
            "reviewer identity and role must each contain at least 3 chars"
        )
    reviewed_at_utc = _require_utc(reviewed_at_utc)

    project = project.resolve()
    human_review = human_review.resolve()
    hrr002_review = hrr002_review.resolve()
    rationale_file = rationale_file.resolve()
    _verify_human_review(human_review)
    _verify_hrr002(hrr002_review)
    amendments = {
        amendment_id: (project / relative_path).resolve()
        for amendment_id, relative_path in AMENDMENTS.items()
    }
    for amendment_id, amendment in amendments.items():
        if not amendment.is_file():
            raise FileNotFoundError(
                f"focused-scope amendment is missing ({amendment_id}): {amendment}"
            )
    rationale = rationale_file.read_text(encoding="utf-8").strip()
    if HUMAN_REVIEW_PLACEHOLDER in rationale:
        raise ValueError("scope-adoption rationale still contains a placeholder")
    if len(rationale) < 40:
        raise ValueError("scope-adoption rationale must contain at least 40 characters")

    result = {
        "schema": SCOPE_ADOPTION_SCHEMA,
        "status": "COMPLETED",
        "decision": "ADOPTED",
        "amendment_ids": list(AMENDMENTS),
        "human_scope_review_attested": True,
        "reviewer": {"identity": reviewer_identity, "role": reviewer_role},
        "reviewed_at_utc": reviewed_at_utc,
        "phase1_effective_decision": "PHASE1_ACCEPTED_FOR_EXPANSION",
        "scope": "development_validation_only",
        "test_data_accessed": False,
        "lodopab_promotion": {
            "decision": "PROMOTED_FOR_FOCUSED_PAPER_DEVELOPMENT",
            "simulated_ct_wording_required": True,
            "required_wording": SIMULATED_CT_WORDING,
            "aapm_equivalence_claim_allowed": False,
        },
        "rationale": rationale,
        "inputs": {
            "human_review_path": str(human_review),
            "human_review_sha256": sha256_file(human_review),
            "hrr002_review_path": str(hrr002_review),
            "hrr002_review_sha256": sha256_file(hrr002_review),
            "amendments": {
                amendment_id: {
                    "path": str(amendment),
                    "sha256": sha256_file(amendment),
                }
                for amendment_id, amendment in amendments.items()
            },
            "rationale_path": str(rationale_file),
            "rationale_sha256": sha256_file(rationale_file),
        },
    }
    write_json_exclusive(output, result)
    return result


def verify_scope_adoption(
    path: Path, *, hyperjax_root: Path | None = None
) -> dict[str, Any]:
    path = path.resolve()
    adoption = _load_json(path)
    required = {
        "schema": SCOPE_ADOPTION_SCHEMA,
        "status": "COMPLETED",
        "decision": "ADOPTED",
        "amendment_ids": list(AMENDMENTS),
        "human_scope_review_attested": True,
        "phase1_effective_decision": "PHASE1_ACCEPTED_FOR_EXPANSION",
        "scope": "development_validation_only",
        "test_data_accessed": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": adoption.get(key)}
        for key, expected in required.items()
        if adoption.get(key) != expected
    }
    promotion = adoption.get("lodopab_promotion")
    if not isinstance(promotion, dict):
        mismatches["lodopab_promotion"] = {"expected": "object", "actual": promotion}
    else:
        promotion_required = {
            "decision": "PROMOTED_FOR_FOCUSED_PAPER_DEVELOPMENT",
            "simulated_ct_wording_required": True,
            "required_wording": SIMULATED_CT_WORDING,
            "aapm_equivalence_claim_allowed": False,
        }
        for key, expected in promotion_required.items():
            if promotion.get(key) != expected:
                mismatches[f"lodopab_promotion.{key}"] = {
                    "expected": expected,
                    "actual": promotion.get(key),
                }
    if mismatches:
        raise ValueError(f"invalid Milestone-4 scope adoption: {mismatches}")

    inputs = adoption.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("scope adoption lacks a hash-bound input map")
    for prefix in ("human_review", "rationale"):
        source = Path(str(inputs.get(f"{prefix}_path", "")))
        expected_digest = str(inputs.get(f"{prefix}_sha256", ""))
        if not source.is_file() or sha256_file(source) != expected_digest:
            raise ValueError(f"scope-adoption input changed or is missing: {prefix}")
    amendment_inputs = inputs.get("amendments")
    if not isinstance(amendment_inputs, dict):
        raise ValueError("scope adoption lacks hash-bound amendments")
    if set(amendment_inputs) != set(AMENDMENTS):
        raise ValueError("scope adoption binds the wrong amendment set")
    for amendment_id, relative_path in AMENDMENTS.items():
        record = amendment_inputs.get(amendment_id)
        if not isinstance(record, dict):
            raise ValueError(f"scope adoption lacks amendment: {amendment_id}")
        source = Path(str(record.get("path", ""))).resolve()
        expected = (source.parents[2] / relative_path).resolve()
        if source != expected:
            raise ValueError(f"scope adoption binds the wrong path: {amendment_id}")
        expected_digest = str(record.get("sha256", ""))
        if not source.is_file() or sha256_file(source) != expected_digest:
            raise ValueError(
                f"scope-adoption amendment changed or is missing: {amendment_id}"
            )
    _verify_human_review(Path(str(inputs["human_review_path"])))
    hrr002_path = Path(str(inputs.get("hrr002_review_path", "")))
    if not hrr002_path.is_file() or sha256_file(hrr002_path) != inputs.get(
        "hrr002_review_sha256"
    ):
        raise ValueError("scope-adoption input changed or is missing: hrr002_review")
    _verify_hrr002(hrr002_path, hyperjax_root=hyperjax_root)
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "reviewer": adoption.get("reviewer"),
        "reviewed_at_utc": adoption.get("reviewed_at_utc"),
        "test_data_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    record = subparsers.add_parser("record")
    record.add_argument("--project", required=True, type=Path)
    record.add_argument("--human-review", required=True, type=Path)
    record.add_argument("--hrr002-review", required=True, type=Path)
    record.add_argument("--rationale-file", required=True, type=Path)
    record.add_argument("--output", required=True, type=Path)
    record.add_argument("--reviewer-identity", required=True)
    record.add_argument("--reviewer-role", required=True)
    record.add_argument("--reviewed-at-utc", required=True)
    record.add_argument("--adopt-amendment-0009", action="store_true", required=True)
    record.add_argument("--adopt-amendment-0011", action="store_true", required=True)
    record.add_argument(
        "--promote-lodopab-as-simulated-ct", action="store_true", required=True
    )
    record.add_argument(
        "--attest-human-scope-review", action="store_true", required=True
    )
    verify = subparsers.add_parser("verify")
    verify.add_argument("--adoption", required=True, type=Path)
    verify.add_argument("--hyperjax-root", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "record":
        result = record_scope_adoption(
            project=args.project,
            human_review=args.human_review,
            hrr002_review=args.hrr002_review,
            rationale_file=args.rationale_file,
            output=args.output,
            reviewer_identity=args.reviewer_identity,
            reviewer_role=args.reviewer_role,
            reviewed_at_utc=args.reviewed_at_utc,
            amendment_0009_adopted=args.adopt_amendment_0009,
            amendment_0011_adopted=args.adopt_amendment_0011,
            lodopab_promoted_as_simulated_ct=args.promote_lodopab_as_simulated_ct,
            human_scope_review_attested=args.attest_human_scope_review,
        )
    else:
        result = verify_scope_adoption(
            args.adoption, hyperjax_root=args.hyperjax_root
        )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
