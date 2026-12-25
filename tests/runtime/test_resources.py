from collections.abc import Callable
from pathlib import Path

import psutil
import pytest

from tests.support.run_log import logged
from tests.support.workspace import runtime_text, write_runtime_config
from tomotax.runtime import resources
from tomotax.runtime.resources import monitored_resources, processor_name
from tomotax.types import LogEvent, ProcessorDescription


def test_a_run_ends_with_its_highest_resource_readings() -> None:
    write_runtime_config(runtime_text({"report_every_seconds": 0.01}))
    with monitored_resources():
        while len(logged(LogEvent.RESOURCE_SAMPLE)) < 2:
            pass
    (summary,) = logged(LogEvent.RESOURCE_SUMMARY)
    samples = [item["memory_gib"] for item in logged(LogEvent.RESOURCE_SAMPLE)]
    assert summary["memory_gib"] == max(samples)
    assert float(summary["memory_gib"]) > 0


def test_unreadable_counters_are_logged_and_do_not_stop_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_process() -> psutil.Process:
        raise psutil.AccessDenied(1)

    monkeypatch.setattr(psutil, "Process", no_process)
    with monitored_resources():
        pass
    details = [item["detail"] for item in logged(LogEvent.RESOURCE_UNREADABLE)]
    assert [detail.partition(":")[0] for detail in details] == ["psutil"]


def _listing(path: Path) -> Callable[[ProcessorDescription], Path]:
    def opened(_: ProcessorDescription) -> Path:
        return path

    return opened


def test_the_processor_is_named_or_marked_as_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    listing = tmp_path / "processors"
    monkeypatch.setattr(resources, "Path", _listing(listing))
    texts = {"model name : Small Chip 9\n": "Small Chip 9", "": ProcessorDescription.UNKNOWN}
    for text, name in texts.items():
        listing.write_text(text, encoding="utf-8")
        processor_name.cache_clear()
        assert processor_name() == name
    processor_name.cache_clear()
