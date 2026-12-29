import pytest

from tests.support.records import (
    planned_outcomes,
    some_deployments,
    store,
    store_deployments,
)
from tests.support.workspace import change_runtime, change_study
from tomotax.paths import SourceFile, study_record_path
from tomotax.reporting.records import (
    load_deployments,
    load_studies,
    record_deployments,
)
from tomotax.runtime.storage import current_provenance
from tomotax.types import DataIntegrityError, FileDigest, FlowCount, ScoreReference, Seed, Study
from tomotax.types import TestExclusions as ExclusionCounts

BOTH = (Study.DETECTION, Study.ROBUSTNESS)


def test_a_record_keeps_every_digit_and_its_origin() -> None:
    outcomes = planned_outcomes(Study.DETECTION)
    store(Study.DETECTION, outcomes)
    (record,) = load_studies([Study.DETECTION])
    assert record.outcomes == tuple(outcomes)
    assert record.provenance == current_provenance()


def test_a_missing_or_damaged_record_is_named() -> None:
    with pytest.raises(DataIntegrityError, match=r"detection\.json is missing"):
        load_studies([Study.DETECTION])
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    study_record_path(Study.DETECTION).write_text("{", encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="unreadable"):
        load_studies([Study.DETECTION])


def test_an_incomplete_record_is_rejected() -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION)[:-1])
    with pytest.raises(DataIntegrityError, match="has no outcome"):
        load_studies([Study.DETECTION])


def test_studies_of_different_origin_are_never_mixed() -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    change_study("statistics", "resamples", value=5)
    store(Study.ROBUSTNESS, planned_outcomes(Study.ROBUSTNESS))
    with pytest.raises(DataIntegrityError, match="must be the same"):
        load_studies(BOTH)


def test_studies_from_different_devices_are_never_mixed() -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    store_deployments()
    change_runtime("device", value="cuda")
    store(Study.ROBUSTNESS, planned_outcomes(Study.ROBUSTNESS))
    with pytest.raises(DataIntegrityError, match="cuda"):
        load_studies(BOTH)
    with pytest.raises(DataIntegrityError, match="cuda"):
        load_deployments(current_provenance())


def test_a_swapped_study_record_cannot_redirect_publication() -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    study_record_path(Study.ROBUSTNESS).write_bytes(study_record_path(Study.DETECTION).read_bytes())
    with pytest.raises(DataIntegrityError, match="Expected robustness"):
        load_studies([Study.ROBUSTNESS])


def test_a_single_study_cannot_be_reinterpreted_with_changed_settings() -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    change_study("statistics", "resamples", value=5)
    with pytest.raises(DataIntegrityError, match="Restore the measured study configuration"):
        load_studies([Study.DETECTION])


def _other_code(_files: tuple[SourceFile, ...]) -> str:
    return "0" * 64


def test_a_single_study_cannot_be_published_with_stale_measurement_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    monkeypatch.setattr("tomotax.runtime.storage.code_digest", _other_code)
    with pytest.raises(DataIntegrityError, match="measurement code"):
        load_studies([Study.DETECTION])


def test_tree_training_threads_must_match_across_studies() -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    change_runtime("cpu_threads", value=2)
    store(Study.ROBUSTNESS, planned_outcomes(Study.ROBUSTNESS))
    with pytest.raises(DataIntegrityError, match="must be the same"):
        load_studies(BOTH)


@pytest.mark.parametrize("field", ["dataset", "labels", "seed", "method"])
def test_missing_entire_dimension_is_rejected(field: str) -> None:
    rows = planned_outcomes(Study.DETECTION)
    missing = rows[0].model_dump_json(include={field})
    store(Study.DETECTION, [row for row in rows if row.model_dump_json(include={field}) != missing])
    with pytest.raises(DataIntegrityError, match="Missing planned"):
        load_studies([Study.DETECTION])


def test_missing_robustness_condition_is_rejected() -> None:
    rows = planned_outcomes(Study.ROBUSTNESS)
    store(Study.ROBUSTNESS, [row for row in rows if row.condition != rows[0].condition])
    with pytest.raises(DataIntegrityError, match="Missing planned"):
        load_studies([Study.ROBUSTNESS])


def test_substituted_seed_cannot_pass_a_row_count_check() -> None:
    rows = planned_outcomes(Study.DETECTION)
    replaced = [
        row.model_copy(update={"seed": Seed(99)}) if row.seed == rows[0].seed else row
        for row in rows
    ]
    store(Study.DETECTION, replaced)
    with pytest.raises(DataIntegrityError, match="Unexpected run"):
        load_studies([Study.DETECTION])


def test_missing_and_duplicate_deployments_are_rejected() -> None:
    rows = some_deployments()
    for invalid in (rows[1:], (*rows[1:], rows[1])):
        record_deployments(invalid)
        with pytest.raises(DataIntegrityError, match="deployment inventory"):
            load_deployments(current_provenance())


@pytest.mark.parametrize("field", ["data", "partition"])
def test_paired_runs_must_share_the_same_inputs(field: str) -> None:
    rows = planned_outcomes(Study.DETECTION)
    changed = rows[0].sample.model_copy(update={field: "c" * 64})
    rows[0] = rows[0].model_copy(update={"sample": changed})
    store(Study.DETECTION, rows)
    with pytest.raises(DataIntegrityError, match="Inconsistent"):
        load_studies([Study.DETECTION])


def test_studies_must_agree_on_shared_draws() -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    store_deployments()
    rows = planned_outcomes(Study.COMPONENTS)
    changed = rows[0].sample.model_copy(update={"partition": "c" * 64})
    store(Study.COMPONENTS, [row.model_copy(update={"sample": changed}) for row in rows])
    with pytest.raises(DataIntegrityError, match="Inconsistent partition"):
        load_studies([Study.DETECTION, Study.COMPONENTS])


def test_deployment_must_use_the_detection_split() -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    rows = some_deployments()
    changed = rows[0].sample.model_copy(update={"partition": "c" * 64})
    record_deployments((rows[0].model_copy(update={"sample": changed}), *rows[1:]))
    (record,) = load_studies([Study.DETECTION])
    with pytest.raises(DataIntegrityError, match="Inconsistent partition"):
        _ = record.deployments


def test_record_rejects_an_edited_metric_even_with_a_complete_inventory() -> None:
    rows = planned_outcomes(Study.DETECTION)
    changed = rows[0].detection.model_copy(update={"macro_f1": 0.999})
    store(Study.DETECTION, rows)
    path = study_record_path(Study.DETECTION)
    original = path.read_text("utf-8")
    edited = original.replace(rows[0].detection.model_dump_json(), changed.model_dump_json(), 1)
    assert edited != original
    path.write_text(edited, encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="metrics disagree"):
        load_studies([Study.DETECTION])


def test_matching_digests_do_not_excuse_mismatched_test_support() -> None:
    rows = planned_outcomes(Study.DETECTION)
    evidence = rows[0].evidence
    multiplied = evidence.model_copy(
        update={
            "confusion": tuple(tuple(2 * count for count in row) for row in evidence.confusion),
            "bins": tuple(
                item.model_copy(
                    update={
                        "flows": 2 * item.flows,
                        "correct": 2 * item.correct,
                        "confidence_sum": 2 * item.confidence_sum,
                    }
                )
                for item in evidence.bins
            ),
        }
    )
    rows[0] = rows[0].model_copy(update={"evidence": multiplied})
    store(Study.DETECTION, rows)
    with pytest.raises(DataIntegrityError, match="Inconsistent test class support"):
        load_studies([Study.DETECTION])


def test_deployment_fingerprint_mode_must_match_measurements() -> None:
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    change_runtime("fingerprints", value="bypass")
    store_deployments()
    change_runtime("fingerprints", value="strict")
    (record,) = load_studies([Study.DETECTION])
    with pytest.raises(DataIntegrityError, match="Fingerprint mode"):
        _ = record.deployments


def test_confirmation_rejects_outcomes_without_scores() -> None:
    change_study("experiments", "seeds", "confirmation", value=[10, 11])
    change_study("experiments", "seed_group", value="confirmation")
    store(Study.DETECTION, planned_outcomes(Study.DETECTION))
    with pytest.raises(DataIntegrityError, match="confirmation outcome needs a score archive"):
        load_studies([Study.DETECTION])


def test_a_shared_split_rejects_inconsistent_score_row_order() -> None:
    rows = planned_outcomes(Study.DETECTION)
    reference = ScoreReference(
        unit=FileDigest("c" * 64), content=FileDigest("d" * 64), rows=FileDigest("e" * 64)
    )
    rows[1] = rows[1].model_copy(update={"score": reference})
    store(Study.DETECTION, rows)
    with pytest.raises(DataIntegrityError, match="Inconsistent score row order"):
        load_studies([Study.DETECTION])


def test_a_shared_split_rejects_inconsistent_exclusion_counts() -> None:
    rows = planned_outcomes(Study.DETECTION)
    exclusions = ExclusionCounts(training_overlap=FlowCount(1), repeated_input_class=FlowCount(0))
    rows[1] = rows[1].model_copy(update={"test_exclusions": exclusions})
    store(Study.DETECTION, rows)
    with pytest.raises(DataIntegrityError, match="Inconsistent test exclusions"):
        load_studies([Study.DETECTION])
