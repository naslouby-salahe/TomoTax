import pytest

from tests.support.outcomes import small_study
from tests.support.records import store, store_deployments
from tests.support.workspace import change_study, runtime_text, write_runtime_config
from tomotax.paths import study_record_path
from tomotax.reporting.records import (
    check_other_publications,
    load_deployments,
    load_studies,
    record_publication,
)
from tomotax.runtime.provenance import current_provenance
from tomotax.types import DataIntegrityError, Study

BOTH = (Study.DETECTION, Study.ROBUSTNESS)


def test_a_record_keeps_every_digit_and_its_origin() -> None:
    outcomes = small_study()
    store(Study.DETECTION, outcomes)
    (record,) = load_studies([Study.DETECTION])
    assert record.outcomes == tuple(outcomes)
    assert record.provenance == current_provenance()


def test_a_missing_or_damaged_record_is_named() -> None:
    with pytest.raises(DataIntegrityError, match=r"detection\.json is missing"):
        load_studies([Study.DETECTION])
    store(Study.DETECTION, small_study())
    study_record_path(Study.DETECTION).write_text("{", encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="unreadable"):
        load_studies([Study.DETECTION])


def test_an_incomplete_record_is_rejected() -> None:
    store(Study.DETECTION, small_study()[:-1])
    with pytest.raises(DataIntegrityError, match="has no outcome"):
        load_studies([Study.DETECTION])


def test_studies_of_different_origin_are_never_mixed() -> None:
    store(Study.DETECTION, small_study())
    change_study("statistics", "resamples", value=5)
    store(Study.ROBUSTNESS, small_study())
    with pytest.raises(DataIntegrityError, match="must be the same"):
        load_studies(BOTH)


def test_studies_from_different_devices_are_never_mixed() -> None:
    store(Study.DETECTION, small_study())
    store_deployments()
    write_runtime_config(runtime_text({"device": "cuda"}))
    store(Study.ROBUSTNESS, small_study())
    with pytest.raises(DataIntegrityError, match="cuda"):
        load_studies(BOTH)
    with pytest.raises(DataIntegrityError, match="cuda"):
        load_deployments(current_provenance())


def test_one_study_is_not_published_beside_results_of_other_origin() -> None:
    store(Study.DETECTION, small_study())
    (record,) = load_studies([Study.DETECTION])
    record_publication(record)
    store(Study.ROBUSTNESS, small_study())
    check_other_publications(load_studies([Study.ROBUSTNESS]))
    change_study("statistics", "resamples", value=5)
    store(Study.ROBUSTNESS, small_study())
    with pytest.raises(DataIntegrityError, match="must be the same"):
        check_other_publications(load_studies([Study.ROBUSTNESS]))


def test_a_swapped_study_record_cannot_redirect_publication() -> None:
    store(Study.DETECTION, small_study())
    study_record_path(Study.ROBUSTNESS).write_bytes(study_record_path(Study.DETECTION).read_bytes())
    with pytest.raises(DataIntegrityError, match="Expected robustness"):
        load_studies([Study.ROBUSTNESS])


def test_a_single_study_cannot_be_reinterpreted_with_changed_settings() -> None:
    store(Study.DETECTION, small_study())
    change_study("statistics", "resamples", value=5)
    with pytest.raises(DataIntegrityError, match="Restore the measured study configuration"):
        load_studies([Study.DETECTION])


def test_a_single_study_cannot_be_published_with_stale_measurement_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store(Study.DETECTION, small_study())
    monkeypatch.setattr("tomotax.runtime.provenance.program_digest", lambda: "0" * 64)
    with pytest.raises(DataIntegrityError, match="measurement code"):
        load_studies([Study.DETECTION])


def test_tree_training_threads_must_match_across_studies() -> None:
    store(Study.DETECTION, small_study())
    write_runtime_config(runtime_text({"cpu_threads": 2}))
    store(Study.ROBUSTNESS, small_study())
    with pytest.raises(DataIntegrityError, match="must be the same"):
        load_studies(BOTH)
