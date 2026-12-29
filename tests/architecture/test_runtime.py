import textwrap
from functools import cache

from tests.architecture.analysis.call_graph import (
    CallGraph,
    build_call_graph,
    build_call_graph_from_sources,
)
from tests.architecture.analysis.logging_rules import (
    FunctionFact,
    commands_without_stage,
    function_facts,
    logging_inside_hot_loops,
    unobserved_orchestrators,
)
from tests.architecture.analysis.rules import (
    SourceUnit,
    read_units,
    rule_exception_handling,
    rule_print,
)
from tests.architecture.analysis.source_index import (
    COMMANDS,
    REPOSITORY_ROOT,
    SOURCE_ROOT,
    TYPE_MODULE,
    production_files,
)

LAYERS = (
    "tomotax.runtime.parallel",
    "tomotax.runtime.compute",
    "tomotax.runtime.storage",
    "tomotax.core",
    "tomotax.datasets",
    "tomotax.learning",
    "tomotax.evaluation",
    "tomotax.federation",
    "tomotax.experiment",
    "tomotax.reporting",
    "tomotax.cli",
)


@cache
def _production() -> tuple[tuple[SourceUnit, ...], CallGraph, dict[str, FunctionFact]]:
    units = read_units(production_files(), REPOSITORY_ROOT, TYPE_MODULE)
    graph = build_call_graph(SOURCE_ROOT, production_files(), ("tomotax.cli.main",))
    return units, graph, function_facts(units, graph)


def _synthetic(*modules: tuple[str, str]) -> dict[str, FunctionFact]:
    units = tuple(
        SourceUnit.parse(f"{name.replace('.', '/')}.py", textwrap.dedent(text))
        for name, text in modules
    )
    graph = build_call_graph_from_sources(
        {name: (f"{name}.py", textwrap.dedent(text)) for name, text in modules}
    )
    return function_facts(units, graph)


def test_every_cli_command_is_a_logged_stage() -> None:
    _, graph, facts = _production()
    commands = {name: graph.roots[name] for name in COMMANDS}
    assert not commands_without_stage(facts, commands)


def test_public_orchestration_and_io_functions_are_observable() -> None:
    _, _, facts = _production()
    assert not unobserved_orchestrators(facts, LAYERS)


def test_no_logging_happens_inside_comprehensions_polling_or_per_sample_loops() -> None:
    _, _, facts = _production()
    assert not logging_inside_hot_loops(facts)


def test_command_without_the_stage_decorator_is_rejected() -> None:
    facts = _synthetic(("app.cli", "def serve():\n    logger.info('x')\n"))
    assert commands_without_stage(facts, {"serve": "app.cli.serve"})


def test_command_decorated_as_a_stage_is_accepted() -> None:
    facts = _synthetic(("app.cli", "@stage\ndef serve():\n    return 1\n"))
    assert not commands_without_stage(facts, {"serve": "app.cli.serve"})


def test_decorated_file_boundary_counts_as_observable() -> None:
    source = "@step\ndef load(path):\n    return path.read_text()\n"
    assert not unobserved_orchestrators(
        _synthetic(("app.experiment.io", source)), ("app.experiment",)
    )


def test_expensive_workflow_without_logging_is_rejected() -> None:
    source = """
        def load_a(): return 1
        def load_b(): return 2
        def load_c(): return 3
        def load_d(): return 4
        def load_e(): return 5
        def load_f(): return 6
        def load_g(): return 7
        def load_h(): return 8

        def run_everything():
            return (
                load_a(), load_b(), load_c(), load_d(), load_e(), load_f(), load_g(), load_h()
            )
        """
    facts = _synthetic(("app.experiment.workflow", source))
    assert unobserved_orchestrators(facts, ("app.experiment",))


def _five_step_workflow() -> str:
    return (
        "\n".join(f"def load_{name}(): return 1" for name in "abcde")
        + "\ndef run_five():\n    return (load_a(), load_b(), load_c(), load_d(), load_e())\n"
    )


def test_five_way_orchestration_is_required_to_log_outside_the_presentation_layer() -> None:
    facts = _synthetic(("app.experiment.five", _five_step_workflow()))
    assert unobserved_orchestrators(facts, ("app.experiment",))


def test_presentation_layer_builders_with_the_same_fan_out_are_not_forced_to_log() -> None:
    facts = _synthetic(("tomotax.reporting.five", _five_step_workflow()))
    assert not unobserved_orchestrators(facts, ("tomotax.reporting",))


def test_workflow_that_logs_or_delegates_to_a_logging_function_is_accepted() -> None:
    logging_source = "def run_everything():\n    logger.info('x')\n    return step_a() + step_b()\n"
    helpers = "def step_a(): return 1\ndef step_b(): return 2\n"
    facts = _synthetic(("app.experiment.workflow", helpers + logging_source))
    assert not unobserved_orchestrators(facts, ("app.experiment",))
    delegating = (
        "def logged_run():\n    logger.info('x')\n    return 1\n"
        + "\n".join(f"def part_{index}(): return {index}" for index in range(8))
        + "\ndef public_run():\n    logged_run()\n    return ("
        + ", ".join(f"part_{index}()" for index in range(8))
        + ")\n"
    )
    facts = _synthetic(("app.experiment.delegate", delegating))
    assert not unobserved_orchestrators(facts, ("app.experiment",))


def test_unlogged_public_file_io_boundary_is_rejected() -> None:
    facts = _synthetic(
        ("app.experiment.io", "def load(path):\n    return path.read_text()\n"),
    )
    assert unobserved_orchestrators(facts, ("app.experiment",))


def test_tiny_pure_numerical_helpers_are_not_forced_to_log() -> None:
    facts = _synthetic(
        ("app.experiment.math", "def mean_of(values):\n    return sum(values) / len(values)\n"),
    )
    assert not unobserved_orchestrators(facts, ("app.experiment",))


def test_private_helpers_and_lower_layers_are_not_forced_to_log() -> None:
    source = "def _read(path):\n    return path.read_text()\n"
    assert not unobserved_orchestrators(
        _synthetic(("app.experiment.private", source)), ("app.experiment",)
    )
    pure_io = "def load(path):\n    return path.read_text()\n"
    assert not unobserved_orchestrators(_synthetic(("app.config", pure_io)), ("app.experiment",))


def test_exception_paths_that_swallow_failures_are_rejected() -> None:
    unit = SourceUnit.parse(
        "src/tomotax/experiment/example.py",
        "def run():\n    try:\n        work()\n    except OSError:\n        pass\n",
    )
    assert rule_exception_handling(unit)
    logged = SourceUnit.parse(
        "src/tomotax/experiment/example.py",
        "def run():\n    try:\n        work()\n    except OSError:\n        logger.error('x')\n",
    )
    assert not rule_exception_handling(logged)


def test_print_in_orchestration_is_rejected_but_logging_is_not() -> None:
    printing = SourceUnit.parse(
        "src/tomotax/experiment/example.py", "def run():\n    print('progress')\n"
    )
    assert rule_print(printing)
    logging = SourceUnit.parse(
        "src/tomotax/experiment/example.py", "def run():\n    logger.info('progress')\n"
    )
    assert not rule_print(logging)


def test_logging_inside_comprehensions_polling_and_per_sample_loops_is_rejected() -> None:
    nested = """
        def run(rows):
            for outer in rows:
                for inner in outer:
                    logger.info('row')
        """
    comprehension = """
        def run(rows):
            return [logger.info('row') for row in rows]
        """
    polling = """
        def run(queue):
            while queue:
                logger.info('poll')
        """
    per_sample = """
        def run(rows):
            for row in rows:
                logger.info('row')
        """
    allowed = """
        def run(sources):
            for source in sources:
                logger.info('source')
        """
    assert logging_inside_hot_loops(_synthetic(("app.hot2", comprehension)))
    assert logging_inside_hot_loops(_synthetic(("app.hot3", polling)))
    assert logging_inside_hot_loops(_synthetic(("app.hot4", per_sample)))
    assert not logging_inside_hot_loops(_synthetic(("app.ok", allowed)))
    assert not logging_inside_hot_loops(
        _synthetic(("app.nested", nested.replace("rows", "sources")))
    )


PUBLICATION_SAFEGUARDS = frozenset(
    {
        "tomotax.reporting.records.load_studies",
        "tomotax.runtime.storage.publication_lock",
        "tomotax.runtime.storage.staged_folders",
    }
)


def missing_publication_safeguards(graph: CallGraph) -> frozenset[str]:
    actual = graph.edges.get("tomotax.reporting.results.publish_results", set())
    return PUBLICATION_SAFEGUARDS.difference(actual)


def test_publication_requires_validation_lock_and_staging() -> None:
    _, graph, _ = _production()
    assert not missing_publication_safeguards(graph)


def test_missing_publication_lock_is_reported() -> None:
    sources = {
        "tomotax.reporting.results": (
            "results.py",
            "from tomotax.reporting.records import load_studies\n"
            + "from tomotax.runtime.storage import staged_folders\n"
            + "def publish_results():\n    load_studies()\n    staged_folders()\n",
        ),
        "tomotax.reporting.records": ("records.py", "def load_studies(): pass\n"),
        "tomotax.runtime.storage": ("storage.py", "def staged_folders(): pass\n"),
    }
    graph = build_call_graph_from_sources(sources)
    assert missing_publication_safeguards(graph) == {"tomotax.runtime.storage.publication_lock"}


def destructive_campaign_setup(graph: CallGraph) -> frozenset[str]:
    actual = graph.edges.get("tomotax.cli.prepare_run", set())
    return frozenset(actual.intersection({"tomotax.runtime.storage.clear_directory"}))


def test_campaign_initialization_does_not_clear_stored_work() -> None:
    _, graph, _ = _production()
    assert not destructive_campaign_setup(graph)


def test_destructive_campaign_initialization_is_reported() -> None:
    sources = {
        "tomotax.cli": (
            "cli.py",
            "from tomotax.runtime.storage import clear_directory\n"
            + "def prepare_run():\n    clear_directory()\n",
        ),
        "tomotax.runtime.storage": ("storage.py", "def clear_directory(): pass\n"),
    }
    graph = build_call_graph_from_sources(sources)
    assert destructive_campaign_setup(graph) == {"tomotax.runtime.storage.clear_directory"}


def missing_scaled_holdout_guard(graph: CallGraph) -> frozenset[str]:
    actual = graph.edges.get("tomotax.datasets.sites.draw_sites", set())
    return frozenset({"tomotax.datasets.sites.guard_scaled_test"}.difference(actual))


def test_site_draws_apply_scaled_holdout_guard() -> None:
    _, graph, _ = _production()
    assert not missing_scaled_holdout_guard(graph)


def test_missing_scaled_holdout_guard_is_reported() -> None:
    sources = {"tomotax.datasets.sites": ("sites.py", "def draw_sites(): pass\n")}
    graph = build_call_graph_from_sources(sources)
    assert missing_scaled_holdout_guard(graph) == {"tomotax.datasets.sites.guard_scaled_test"}
