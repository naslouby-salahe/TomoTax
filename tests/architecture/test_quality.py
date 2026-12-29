import ast
import hashlib
import re
import subprocess
import textwrap
from collections import Counter, defaultdict
from collections.abc import Callable
from functools import cache
from pathlib import Path

import pytest

from tests.architecture.analysis.call_graph import (
    CallGraph,
    Reachability,
    SymbolKind,
    build_call_graph,
    build_call_graph_from_sources,
    callable_records,
    dead_enum_members,
    orphans,
    reachability,
)
from tests.architecture.analysis.duplication import (
    block_clones,
    duplicate_enums,
    function_clones,
    record_clones,
    wrapper_only_classes,
    wrapper_only_functions,
)
from tests.architecture.analysis.rules import (
    LOG_METHODS,
    SourceUnit,
    argument_count,
    contains_logging,
    cyclomatic_complexity,
    function_length,
    function_nodes,
    import_cycles,
    read_units,
    record_fields,
)
from tests.architecture.analysis.source_index import (
    COMMANDS,
    REPOSITORY_ROOT,
    SOURCE_ROOT,
    TYPE_MODULE,
    production_files,
    project_table,
)
from tomotax.types import Dataset

ASSISTANT_DIGESTS = frozenset(
    {
        "053ea4804ef1bb33d4a3d6fb024a614b6d257cebc2bc7cd915da9c9522f37ffc",
        "3ea125d0bff386e6754b3782b300016fc79a9cf8f8669c0a5c3db64467ddb681",
        "57de4cf40144bdf7d00010f2f5557a7d642c2b9705309bfade167dd313e2ca93",
        "5d72436256ada53828b51895a94bb8489e9f1ac4fe937a8024ef1594e7045ff6",
        "60965168ce762e949600281ba6d01fee136e5b6e8257b1f216f9025ed324474c",
        "7d3194f79e645c42e4396dda38be04766810ec6a00d00aced3ffc2a0a1f1a9ef",
        "c70eca6b0f88f44d81a41311647e50fda1ac454ec04ffd442b0eb4743a993131",
        "c857d09db23e6822e3600bc06ad8d58f92ed62bc8efd81c753f77048662cb97d",
    }
)
PRIVATE_REFERENCE = re.compile(r"\bdoc[s]/|literatur[e]/")
IGNORE_FILE = ".gitignore"
PUBLISHED_PREFIX = "published_"
REPORTING_FOLDER = "src/tomotax/reporting/"
LAYER_ORDER = (
    "cli",
    "reporting",
    "experiment",
    "federation",
    "core",
    "datasets",
    "learning",
    "evaluation",
    "runtime",
    "paths",
    "config",
    "types",
)


def _tracked_texts() -> dict[str, str]:
    listing = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    paths = [REPOSITORY_ROOT / name for name in listing.stdout.splitlines()]
    return {
        str(path.relative_to(REPOSITORY_ROOT)): path.read_text(encoding="utf-8", errors="replace")
        for path in paths
        if path.is_file()
    }


def names_an_assistant(text: str) -> bool:
    words: set[str] = set(re.findall(r"[a-z]+", text.lower()))
    return any(hashlib.sha256(word.encode()).hexdigest() in ASSISTANT_DIGESTS for word in words)


def publishes_results(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} writes published results outside reporting"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.Name)
        and node.id.startswith(PUBLISHED_PREFIX)
        and not unit.label.startswith(REPORTING_FOLDER)
    ]


def test_no_tracked_file_names_an_assistant() -> None:
    assert not [name for name, text in _tracked_texts().items() if names_an_assistant(text)]


def test_the_assistant_rule_reads_whole_words() -> None:
    assert not names_an_assistant("a plain sentence about malware")


def test_tracked_files_never_point_at_private_documents() -> None:
    assert not [
        name
        for name, text in _tracked_texts().items()
        if name != IGNORE_FILE
        and not PRIVATE_REFERENCE.match(name)
        and PRIVATE_REFERENCE.search(text)
    ]


def test_there_is_no_scripts_folder() -> None:
    assert not [name for name in _tracked_texts() if name.startswith("scripts/")]


def test_only_reporting_writes_published_results() -> None:
    units = read_units(production_files(), REPOSITORY_ROOT, TYPE_MODULE)
    outside = [unit for unit in units if unit.label != "src/tomotax/paths.py"]
    assert not [finding for unit in outside for finding in publishes_results(unit)]


@pytest.mark.parametrize(
    ("label", "rejected"),
    [("src/tomotax/experiment/runs.py", True), ("src/tomotax/reporting/tables.py", False)],
)
def test_the_results_rule_depends_on_the_folder(label: str, *, rejected: bool) -> None:
    unit = SourceUnit.parse(label, "target = published_table_path(name)\n")
    assert bool(publishes_results(unit)) is rejected


def test_the_import_contract_lists_the_layers_in_order() -> None:
    contracts = project_table("tool", "importlinter")["contracts"]
    assert tuple(re.findall(r"tomotax\.(\w+)", str(contracts))) == LAYER_ORDER


UNIT_TESTS = REPOSITORY_ROOT / "tests" / "unit"


def misplaced_tests(tests: Path, source: Path) -> list[str]:
    found: list[str] = []
    for path in sorted(tests.rglob("*.py")):
        place = path.relative_to(tests)
        module = place.with_name(place.name.removeprefix("test_"))
        if not (source / module).is_file():
            found.append(str(place))
    return found


def untested_modules(tests: Path, source: Path) -> list[str]:
    modules = [path.relative_to(source) for path in sorted(source.rglob("*.py"))]
    return [
        str(module)
        for module in modules
        if module.name != "__init__.py"
        and not (tests / module.with_name(f"test_{module.name}")).is_file()
    ]


def test_the_tests_mirror_the_source_tree() -> None:
    assert not misplaced_tests(UNIT_TESTS, SOURCE_ROOT)


def test_every_source_module_has_its_own_test_file() -> None:
    assert not untested_modules(UNIT_TESTS, SOURCE_ROOT)


def test_a_module_without_a_test_file_is_reported(tmp_path: Path) -> None:
    for name in ("src/core/__init__.py", "src/core/game.py", "src/core/cells.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    (tmp_path / "tests/core").mkdir(parents=True)
    (tmp_path / "tests/core/test_game.py").touch()
    assert untested_modules(tmp_path / "tests", tmp_path / "src") == ["core/cells.py"]


def test_the_source_tree_holds_only_python() -> None:
    files = [path for path in SOURCE_ROOT.rglob("*") if path.is_file()]
    assert not [path for path in files if path.suffix not in {".py", ".pyc"}]


def test_a_test_without_a_source_module_is_misplaced(tmp_path: Path) -> None:
    for name in ("src/core/game.py", "tests/core/test_game.py", "tests/test_core.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    assert misplaced_tests(tmp_path / "tests", tmp_path / "src") == ["test_core.py"]


LOGS_MODULE = SOURCE_ROOT / "runtime" / "logs.py"
PATHS_MODULE = SOURCE_ROOT / "paths.py"
LOGGING_LIBRARIES = frozenset({"logging", "structlog"})
GENERIC_MODULES = frozenset({"common", "core", "helpers", "misc", "utils"})
DOCKER_FILES = frozenset(
    {".dockerignore", "docker-compose.yaml", "docker-compose.yml", "dockerfile"}
)
REPOSITORY_DIRECTORIES = frozenset({"configs", "data", "outputs", "results", "src", "tests"})
UNFINISHED_MARKER = re.compile(
    r"\b(?:TODO|FIXME|XXX|HACK|NOT\s+IMPLEMENTED|PLACEHOLDER)\b", re.IGNORECASE
)
FILE_LITERAL = re.compile(r"\.(?:csv|gz|json|npy|npz|parquet|pt|toml|yaml|yml)$|/")

FROZEN_BASE = "FrozenRecord"
FIXED_NUMBERS = frozenset({"LogLevel", "Unit"})
FROZEN_DATACLASS = "frozen=True, slots=True"


def _units_hygiene(*excluded: str) -> tuple[SourceUnit, ...]:
    files = tuple(path for path in production_files() if path.name not in excluded)
    return read_units(files, REPOSITORY_ROOT, TYPE_MODULE)


def import_shortcuts(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} imports relatively or by wildcard"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.ImportFrom)
        and (node.level > 0 or any(alias.name == "*" for alias in node.names))
    ]


def initializer_code(unit: SourceUnit) -> list[str]:
    is_initializer = unit.label.endswith("__init__.py")
    return [f"{unit.label} holds code"] if is_initializer and unit.text.strip() else []


def docstrings(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} has a docstring"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and ast.get_docstring(node, clean=False) is not None
    ]


def unfinished_markers(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.label}:{number} unfinished work marker"
        for number, line in enumerate(unit.text.splitlines(), start=1)
        if UNFINISHED_MARKER.search(line)
    ]


def numeric_defaults(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} {node.name} has a numeric default"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        for default in (*node.args.defaults, *node.args.kw_defaults)
        if isinstance(default, ast.Constant)
        and isinstance(default.value, int | float)
        and not isinstance(default.value, bool)
    ]


def _is_text(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def path_literals(unit: SourceUnit) -> list[str]:
    found: list[str] = []
    for node in ast.walk(unit.tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and (FILE_LITERAL.search(node.value) or node.value in REPOSITORY_DIRECTORIES)
        ):
            found.append(f"{unit.at(node)} path literal {node.value!r}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and _is_text(node.right):
            found.append(f"{unit.at(node)} manual path concatenation")
    return found


def logging_library_imports(unit: SourceUnit) -> list[str]:
    found: list[str] = []
    for node in ast.walk(unit.tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        if any(module.split(".")[0] in LOGGING_LIBRARIES for module in modules):
            found.append(f"{unit.at(node)} imports a logging library")
    return found


def log_calls(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} logs directly; decorate with stage or step"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in LOG_METHODS
    ]


def unfrozen_records(unit: SourceUnit) -> list[str]:
    found: list[str] = []
    for node in ast.walk(unit.tree):
        if not isinstance(node, ast.ClassDef):
            continue
        bases = {ast.unparse(base) for base in node.bases}
        decorators = [ast.unparse(item) for item in node.decorator_list]
        if "BaseModel" in bases and node.name != FROZEN_BASE:
            found.append(f"{unit.at(node)} {node.name} must extend {FROZEN_BASE}")
        if any(
            item.startswith("dataclass") and FROZEN_DATACLASS not in item for item in decorators
        ):
            found.append(f"{unit.at(node)} {node.name} must be a frozen slotted dataclass")
    return found


def record_defaults(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(item)} {node.name} gives a record field a default"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.ClassDef)
        for item in record_fields(node)
        if item.value is not None
    ]


def hidden_tunables(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} {node.name} hides a tunable number; put it in configs/"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.ClassDef)
        and node.name not in FIXED_NUMBERS
        and "IntEnum" in {ast.unparse(base) for base in node.bases}
    ]


def silent_handlers(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} handler neither raises nor logs"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.ExceptHandler)
        and not any(isinstance(item, ast.Raise) for item in ast.walk(node))
        and not contains_logging(node)
    ]


def _tracked_and_new_files() -> list[str]:
    listing = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return listing.stdout.splitlines()


@pytest.mark.parametrize(
    "check",
    [
        docstrings,
        import_shortcuts,
        initializer_code,
        unfinished_markers,
        numeric_defaults,
        silent_handlers,
        unfrozen_records,
        record_defaults,
        hidden_tunables,
    ],
)
def test_production_follows_hygiene_rule(check: Callable[[SourceUnit], list[str]]) -> None:
    assert not [finding for unit in _units_hygiene() for finding in check(unit)]


def test_paths_are_built_only_by_the_paths_module() -> None:
    units = _units_hygiene(PATHS_MODULE.name, TYPE_MODULE.name)
    assert not [finding for unit in units for finding in path_literals(unit)]


def test_only_the_logs_module_imports_logging_libraries_or_calls_a_logger() -> None:
    units = _units_hygiene(LOGS_MODULE.name)
    assert not [finding for unit in units for finding in logging_library_imports(unit)]
    assert not [finding for unit in units for finding in log_calls(unit)]


def test_no_generic_dumping_ground_modules() -> None:
    assert not [path for path in production_files() if path.stem in GENERIC_MODULES]


def test_no_container_files() -> None:
    names = _tracked_and_new_files()
    assert not [name for name in names if name.rsplit("/", 1)[-1].lower() in DOCKER_FILES]


def test_production_never_generates_narrative_markdown() -> None:
    assert not [
        unit.at(node)
        for unit in _units_hygiene()
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.endswith(".md")
    ]


@pytest.mark.parametrize(
    ("check", "source"),
    [
        (docstrings, 'def run():\n    """Explain."""\n'),
        (unfinished_markers, "name = 'TODO'\n"),
        (numeric_defaults, "def run(limit=3): ...\n"),
        (path_literals, "target = 'outputs/run'\n"),
        (path_literals, "target = root / 'run'\n"),
        (logging_library_imports, "import structlog\n"),
        (logging_library_imports, "from logging import getLogger\n"),
        (log_calls, "logger.info(LogEvent.OPERATION_STARTED)\n"),
        (unfrozen_records, "class Loose(BaseModel):\n    name: Name\n"),
        (unfrozen_records, "@dataclass\nclass Loose:\n    name: Name\n"),
        (record_defaults, "class Note(FrozenRecord):\n    name: Name = fallback\n"),
        (hidden_tunables, "class Monitoring(IntEnum):\n    INTERVAL_SECONDS = 5\n"),
        (silent_handlers, "try:\n    run()\nexcept OSError:\n    recover()\n"),
    ],
)
def test_hygiene_rule_rejects_its_mutation(
    check: Callable[[SourceUnit], list[str]], source: str
) -> None:
    assert check(SourceUnit.parse("src/tomotax/example.py", textwrap.dedent(source)))


HISTORY_WORDS = frozenset(
    {
        "legacy",
        "old",
        "previous",
        "historical",
        "historically",
        "obsolete",
        "deprecated",
        "workaround",
        "hack",
        "kludge",
        "shim",
        "wip",
        "todo",
        "fixme",
        "xxx",
        "scratch",
        "prototype",
        "interim",
        "stopgap",
        "formerly",
        "previously",
        "milestone",
        "roadmap",
    }
)
PROJECT_STEP_TOKEN = re.compile(
    r"^(?:[mjrtu]\d+|a[1-7]|b[1-7]|e[1-3]|f[2-6]|g[0-2]|p[1-5]|st\d+|fp)$"
)
VERSION_TOKEN = re.compile(r"^v\d+$")


def _tokens(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [token.lower() for token in re.split(r"[_\W]+", spaced) if token]


def _declared_names(tree: ast.Module) -> list[tuple[str, int]]:
    names: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.append((node.name, node.lineno))
        elif isinstance(node, ast.Name):
            names.append((node.id, node.lineno))
        elif isinstance(node, ast.Attribute):
            names.append((node.attr, node.lineno))
        elif isinstance(node, ast.arg | ast.keyword) and node.arg is not None:
            names.append((node.arg, node.lineno))
    return names


def weird_name_findings(label: str, text: str) -> list[str]:
    findings: list[str] = []
    for name, line in _declared_names(ast.parse(text)):
        for token in _tokens(name):
            if token in HISTORY_WORDS:
                findings.append(f"{label}:{line} {name}: history or scratch word {token!r}")
            elif PROJECT_STEP_TOKEN.match(token) or VERSION_TOKEN.match(token):
                findings.append(f"{label}:{line} {name}: internal step or version tag {token!r}")
    return findings


def _repository_findings() -> list[str]:
    findings: list[str] = []
    for root in (SOURCE_ROOT, REPOSITORY_ROOT / "tests"):
        for path in sorted(root.rglob("*.py")):
            findings.extend(
                weird_name_findings(
                    str(path.relative_to(REPOSITORY_ROOT)), path.read_text(encoding="utf-8")
                )
            )
    return findings


def test_no_history_or_internal_step_names_in_source_or_tests() -> None:
    assert not _repository_findings()


@pytest.mark.parametrize(
    "source",
    [
        "def legacy_loader(): ...\n",
        "class HistoricalPolicy: ...\n",
        "x = obj.deprecated_value\n",
        "def run_m5(): ...\n",
        "def run_f2(): ...\n",
        "def f(u3): ...\n",
        "class Schema:\n    TON_IOT_ZEEK_ENGINEERED_V1 = 1\n",
        "workaround_count = 3\n",
        "def todo_later(): ...\n",
        "call(previously_used=1)\n",
        "milestone_count = 3\n",
        "def load_roadmap(): ...\n",
        "def previous_margins(): ...\n",
        "old_rows = 1\n",
        "run_fp()\n",
        "def camouflage_e2(): ...\n",
    ],
)
def test_naming_rule_rejects_internal_history_and_step_names(source: str) -> None:
    assert weird_name_findings("src/tomotax/example.py", source)


@pytest.mark.parametrize(
    "source",
    [
        "def load_scenario(): ...\n",
        "macro_f1 = 1\n",
        "state = ZeekConnectionState.S0\n",
        "x0 = 1\n",
    ],
)
def test_naming_rule_accepts_domain_vocabulary(source: str) -> None:
    assert not weird_name_findings("src/tomotax/example.py", source)


def unmatched_adapters(files: tuple[Path, ...], datasets: frozenset[str]) -> list[str]:
    adapters = {
        path.stem
        for path in files
        if path.parent.parts[-2:] == ("datasets", "adapters") and path.name != "__init__.py"
    }
    return sorted(adapters ^ datasets)


def excess_modules(files: tuple[Path, ...]) -> int:
    return max(0, sum(path.name != "__init__.py" for path in files) - MAX_MODULES)


def test_every_dataset_has_exactly_one_adapter_file() -> None:
    assert not unmatched_adapters(production_files(), frozenset(Dataset))


def test_the_package_stays_within_its_module_budget() -> None:
    assert not excess_modules(production_files())


def test_layout_rules_reject_extra_modules_and_missing_or_shared_adapters() -> None:
    folder = Path("src/pkg/datasets/adapters")
    assert unmatched_adapters(
        (folder / "first.py", folder / "shared.py"), frozenset({"first"})
    ) == ["shared"]
    assert unmatched_adapters((folder / "__init__.py",), frozenset({"first"})) == ["first"]
    files = tuple(Path("src/pkg") / f"module_{index}.py" for index in range(MAX_MODULES + 2))
    assert excess_modules((*files, folder / "__init__.py")) == 2
    assert not excess_modules(files[:MAX_MODULES])


def test_import_and_initializer_rules_reject_their_mutations() -> None:
    for source in (
        "from . import paths\n",
        "from ..types import Seed\n",
        "from tomotax.types import *\n",
    ):
        assert import_shortcuts(SourceUnit.parse("src/tomotax/core/example.py", source))
    assert not import_shortcuts(SourceUnit.parse("src/tomotax/x.py", "from tomotax import types\n"))
    assert initializer_code(SourceUnit.parse("src/tomotax/core/__init__.py", "size = 1\n"))
    assert not initializer_code(SourceUnit.parse("src/tomotax/core/__init__.py", ""))


def crowded_folders(files: tuple[Path, ...]) -> list[str]:
    modules = Counter(path.parent for path in files if path.name != "__init__.py")
    return [f"{folder} holds {count} modules" for folder, count in modules.items() if count > 9]


def test_source_folders_stay_small_enough_to_scan_at_a_glance() -> None:
    assert not crowded_folders(production_files())


def test_a_crowded_folder_is_rejected() -> None:
    assert crowded_folders(tuple(Path("src/pkg") / f"module_{index}.py" for index in range(10)))


def test_source_release_is_limited_to_public_project_inputs() -> None:
    targets = project_table("tool", "hatch", "build", "targets", "sdist")
    assert targets["only-include"] == [
        "src",
        "tests",
        "typings",
        "configs",
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "Makefile",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".pre-commit-config.yaml",
    ]


MAX_FUNCTION_LINES = 65
MAX_COMPLEXITY = 10
MAX_ARGUMENTS = 4
MAX_FAN_OUT = 20
MAX_CLASS_METHODS = 10
MAX_CLASS_LINES = 140
MAX_MODULE_LINES = 1000
MAX_MODULE_IMPORTS = 14
MAX_MODULES = 40


@cache
def _units_size_limits() -> tuple[SourceUnit, ...]:
    return read_units(production_files(), REPOSITORY_ROOT, TYPE_MODULE)


def _violations(units: tuple[SourceUnit, ...]) -> list[str]:
    found: list[str] = []
    for unit in units:
        for name, node in function_nodes(unit):
            where = f"{unit.label}:{node.lineno} {name}"
            if function_length(node) > MAX_FUNCTION_LINES:
                found.append(f"{where}: {function_length(node)} lines")
            if cyclomatic_complexity(node) > MAX_COMPLEXITY:
                found.append(f"{where}: complexity {cyclomatic_complexity(node)}")
            if argument_count(node) > MAX_ARGUMENTS:
                found.append(f"{where}: {argument_count(node)} arguments")
    return found


def _module_imports(units: tuple[SourceUnit, ...]) -> dict[str, set[str]]:
    edges: dict[str, set[str]] = defaultdict(set)
    for unit in units:
        module = unit.label.removeprefix("src/").removesuffix(".py").replace("/", ".")
        module = module.removesuffix(".__init__")
        for node in ast.walk(unit.tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("tomotax"):
                edges[module].add(node.module or "")
            elif isinstance(node, ast.Import):
                edges[module].update(a.name for a in node.names if a.name.startswith("tomotax"))
    return edges


def test_no_function_exceeds_size_complexity_or_argument_limits() -> None:
    assert not _violations(_units_size_limits())


def _fan_out_offenders(graph: CallGraph) -> list[str]:
    callable_kinds = {SymbolKind.FUNCTION, SymbolKind.METHOD}
    return [
        f"{name}: {count}"
        for name, targets in graph.edges.items()
        if graph.symbols[name].kind in callable_kinds
        and (count := len([item for item in targets if graph.symbols[item].kind in callable_kinds]))
        > MAX_FAN_OUT
    ]


def test_no_function_has_extreme_fan_out() -> None:
    graph = build_call_graph(SOURCE_ROOT, production_files(), ("tomotax.cli.main",))
    assert not _fan_out_offenders(graph)


def _god_object_offenders(units: tuple[SourceUnit, ...]) -> list[str]:
    offenders: list[str] = []
    for unit in units:
        if not unit.is_type_module and len(unit.text.splitlines()) > MAX_MODULE_LINES:
            offenders.append(f"{unit.label}: {len(unit.text.splitlines())} lines")
        for node in ast.walk(unit.tree):
            if isinstance(node, ast.ClassDef) and not unit.is_type_module:
                methods = [n for n in node.body if isinstance(n, ast.FunctionDef)]
                if len(methods) > MAX_CLASS_METHODS:
                    offenders.append(f"{unit.label}: {node.name} has {len(methods)} methods")
                length = (node.end_lineno or node.lineno) - node.lineno + 1
                if length > MAX_CLASS_LINES:
                    offenders.append(f"{unit.label}: {node.name} spans {length} lines")
    return offenders


def test_no_class_or_non_type_module_grows_into_a_god_object() -> None:
    assert not _god_object_offenders(_units_size_limits())


def _coupling_offenders(edges: dict[str, set[str]]) -> dict[str, int]:
    return {
        module: len(targets)
        for module, targets in edges.items()
        if len(targets) > MAX_MODULE_IMPORTS
    }


def test_modules_do_not_couple_to_too_many_project_modules() -> None:
    assert not _coupling_offenders(_module_imports(_units_size_limits()))


def test_production_import_graph_has_no_dependency_cycles() -> None:
    assert not import_cycles(_module_imports(_units_size_limits()))


def _unit(source: str) -> SourceUnit:
    return SourceUnit.parse("src/tomotax/example.py", textwrap.dedent(source))


def test_size_rules_reject_synthetic_extremes() -> None:
    branches = "\n".join(f"    if x == {i}:\n        y += 1" for i in range(25))
    complex_source = f"def f(x):\n    y = 0\n{branches}\n    return y\n"
    assert any("complexity" in v for v in _violations((_unit(complex_source),)))
    long_source = "def g():\n" + "    value = 1\n" * 80 + "    return value\n"
    assert any("lines" in v for v in _violations((_unit(long_source),)))
    wide = "def h(" + ", ".join(f"a{i}" for i in range(12)) + "):\n    return 1\n"
    assert any("arguments" in v for v in _violations((_unit(wide),)))


def test_size_rules_accept_a_small_function() -> None:
    assert not _violations((_unit("def f(a, b):\n    return a + b\n"),))


def test_fan_out_god_module_and_coupling_rules_reject_synthetic_extremes() -> None:
    callees = "\n".join(f"def leaf{i}():\n    return {i}" for i in range(MAX_FAN_OUT + 2))
    calls = "\n".join(f"    leaf{i}()" for i in range(MAX_FAN_OUT + 2))
    sources = {"app.hub": ("app/hub.py", f"{callees}\ndef hub():\n{calls}\n")}
    graph = build_call_graph_from_sources(sources, ("app.hub.hub",))
    assert any("app.hub.hub" in item for item in _fan_out_offenders(graph))
    modules = "\n".join(
        f"    def m{i}(self):\n        return {i}" for i in range(MAX_CLASS_METHODS + 2)
    )
    big_class = _unit(f"class Big:\n{modules}\n")
    assert any("methods" in item for item in _god_object_offenders((big_class,)))
    long_class = _unit("class Long:\n" + "    x = 1\n" * (MAX_CLASS_LINES + 1))
    assert any("spans" in item for item in _god_object_offenders((long_class,)))
    big_module = _unit("x = 1\n" * (MAX_MODULE_LINES + 5))
    assert any("lines" in item for item in _god_object_offenders((big_module,)))
    coupled = {"a": {f"m{i}" for i in range(MAX_MODULE_IMPORTS + 1)}}
    assert _coupling_offenders(coupled) == {"a": MAX_MODULE_IMPORTS + 1}


def test_fan_out_god_module_and_coupling_rules_accept_small_structures() -> None:
    assert not _god_object_offenders((_unit("class Small:\n    def a(self):\n        return 1\n"),))
    assert not _coupling_offenders({"a": {"b", "c"}})
    graph = build_call_graph_from_sources(
        {"app.hub": ("app/hub.py", "def leaf():\n    return 1\ndef hub():\n    leaf()\n")},
        ("app.hub.hub",),
    )
    assert not _fan_out_offenders(graph)


def test_import_cycles_are_detected_and_acyclic_graphs_pass() -> None:
    assert import_cycles({"a": {"b"}, "b": {"c"}, "c": {"a"}}) == [("a", "b", "c")]
    assert not import_cycles({"a": {"b"}, "b": {"c"}, "c": set()})


def test_no_wrapper_only_functions() -> None:
    assert not wrapper_only_functions(_units_duplication())


def test_no_wrapper_only_classes() -> None:
    assert not wrapper_only_classes(_units_duplication())


def test_no_two_enums_describe_one_concept() -> None:
    assert not duplicate_enums(_units_duplication())


@pytest.mark.parametrize(
    ("check", "source"),
    [
        (wrapper_only_functions, "def outer(a, b):\n    return inner(a, b)\n"),
        (wrapper_only_classes, "class Box:\n    value: Label\n"),
        (
            duplicate_enums,
            """
            class Mode(StrEnum):
                A = "a"

            class Kind(StrEnum):
                A = "a"
            """,
        ),
    ],
)
def test_duplication_rule_rejects_its_mutation(
    check: Callable[[tuple[SourceUnit, ...]], list[str]], source: str
) -> None:
    assert check(_sample(source))


def test_duplication_rules_accept_distinct_code() -> None:
    units = _sample(
        """
        def outer(a, b):
            return inner(b, a)

        class Pair:
            left: Label
            right: Label
        """
    )
    assert not wrapper_only_functions(units)
    assert not wrapper_only_classes(units)
    assert not duplicate_enums(units)


def test_a_class_holding_only_shared_settings_is_not_a_wrapper() -> None:
    unit = SourceUnit.parse(
        "src/tomotax/example.py", "class Frozen(Base):\n    model_config: ClassVar[Config]\n"
    )
    assert not wrapper_only_classes((unit,))


def _units_duplication() -> tuple[SourceUnit, ...]:
    return read_units(production_files(), REPOSITORY_ROOT, TYPE_MODULE)


def _sample(source: str) -> tuple[SourceUnit, ...]:
    return (SourceUnit.parse("src/tomotax/example.py", textwrap.dedent(source)),)


ORIGINAL = """
def total(rows, weight):
    kept = [row for row in rows if row.active]
    scaled = [row.size * weight for row in kept]
    return sum(scaled) / len(kept)
"""

COPIES = {
    "renamed-variables": """
        def mean(items, factor):
            chosen = [item for item in items if item.active]
            sized = [item.size * factor for item in chosen]
            return sum(sized) / len(chosen)
        """,
    "added-annotations": """
        def mean(items: Rows, factor: Weight) -> Score:
            chosen: Rows = [item for item in items if item.active]
            sized = [item.size * factor for item in chosen]
            return sum(sized) / len(chosen)
        """,
}


@pytest.mark.parametrize("name", sorted(COPIES))
def test_function_clone_is_reported_despite_cosmetic_changes(name: str) -> None:
    assert function_clones(_sample(ORIGINAL + textwrap.dedent(COPIES[name])))


def test_function_clone_is_reported_when_only_literals_differ() -> None:
    source = """
        def first(rows):
            kept = [row for row in rows if row.size > 3]
            return sum(row.size * 2 for row in kept) / len(kept)

        def second(rows):
            kept = [row for row in rows if row.size > 7]
            return sum(row.size * 5 for row in kept) / len(kept)
        """
    assert function_clones(_sample(source))


@pytest.mark.parametrize(
    "variant",
    [
        "    return sum(scaled) * len(kept)\n",
        "    return max(scaled) / len(kept)\n",
        "    return sum(kept) / len(scaled)\n",
    ],
)
def test_function_with_different_behaviour_is_not_a_clone(variant: str) -> None:
    changed = ORIGINAL.replace("def total(", "def other(").replace(
        "    return sum(scaled) / len(kept)\n", variant
    )
    assert not function_clones(_sample(ORIGINAL + changed))


def test_swapped_parameters_are_not_a_clone() -> None:
    source = """
        def first(low, high):
            return (high.value_of(low) - low.value_of(high)) / high.value_of(high)

        def second(high, low):
            return (high.value_of(low) - low.value_of(high)) / high.value_of(high)
        """
    assert not function_clones(_sample(source))


def test_tiny_functions_are_not_clones() -> None:
    source = "def first(a):\n    return a.name\n\ndef second(b):\n    return b.name\n"
    assert not function_clones(_sample(source))


def test_copied_statement_block_inside_two_different_functions_is_reported() -> None:
    block = """
            {0} = load(path)
            {1} = clean({0})
            {2} = group({1}, key)
            {3} = score({2})
            publish({3})
        """
    source = (
        "def first(path, key):\n    start()"
        + textwrap.dedent(block).format("a", "b", "c", "d").replace("\n", "\n    ")
        + "stop()\n\n"
        + "def second(path, key):\n    prepare()\n    check()"
        + textwrap.dedent(block).format("w", "x", "y", "z").replace("\n", "\n    ")
        + "return None\n"
    )
    units = _sample(source)
    assert not function_clones(units)
    assert block_clones(units)


def test_one_function_does_not_clone_itself() -> None:
    source = "def run(a):\n" + "    step(a)\n" * 8
    assert not block_clones(_sample(source))


def test_records_with_the_same_fields_are_reported() -> None:
    source = """
        class Sample:
            name: FileName
            digest: FileDigest

        class Entry:
            digest: FileDigest
            name: FileName
        """
    assert record_clones(_sample(source))


def test_records_with_different_field_types_are_distinct() -> None:
    source = """
        class Sample:
            name: FileName
            digest: FileDigest

        class Entry:
            name: DirectoryName
            digest: FileDigest
        """
    assert not record_clones(_sample(source))


def test_production_has_no_cloned_functions_blocks_or_records() -> None:
    units = _units_duplication()
    assert not function_clones(units)
    assert not block_clones(units)
    assert not record_clones(units)


def test_a_nested_function_body_is_not_a_copy_of_itself() -> None:
    source = """
        def outer(path):
            def inner(source):
                a = load(source)
                b = clean(a)
                c = group(b, b)
                d = score(c)
                publish(d)

            return inner
        """
    assert not block_clones(_sample(source))


def test_same_named_functions_in_two_files_are_still_compared() -> None:
    body = textwrap.dedent(
        """
        def run(path, key):
            a = load(path)
            b = clean(a)
            c = group(b, key)
            d = score(c)
            publish(d)
        """
    )
    units = (
        SourceUnit.parse("src/tomotax/one.py", body),
        SourceUnit.parse("src/tomotax/two.py", body),
    )
    assert block_clones(units)


def test_class_variables_are_not_record_fields() -> None:
    source = """
        class Sample:
            config: ClassVar[Config]
            version: ClassVar[Version]

        class Entry:
            config: ClassVar[Config]
            version: ClassVar[Version]
        """
    assert not record_clones(_sample(source))


def test_the_tests_have_no_cloned_functions_or_blocks() -> None:
    files = tuple(sorted((REPOSITORY_ROOT / "tests").rglob("*.py")))
    units = read_units(files, REPOSITORY_ROOT, TYPE_MODULE)
    assert not function_clones(units)
    assert not block_clones(units)


PRODUCTION_ENTRY_POINTS = ("tomotax.cli.main",)


@cache
def _production() -> tuple[CallGraph, Reachability]:
    graph = build_call_graph(SOURCE_ROOT, production_files(), PRODUCTION_ENTRY_POINTS)
    return graph, reachability(graph)


def _synthetic(*modules: tuple[str, str]) -> tuple[CallGraph, Reachability]:
    sources = {name: (f"{name}.py", textwrap.dedent(text)) for name, text in modules}
    graph = build_call_graph_from_sources(sources, ("app.cli.main",))
    return graph, reachability(graph)


CLI_MODULE = (
    "app.cli",
    """
    import typer
    from app.service import serve

    app = typer.Typer()

    def hello():
        serve()

    def main():
        app()

    for _command in (hello,):
        app.command()(_command)
    """,
)
SERVICE_MODULE = (
    "app.service",
    """
    def serve():
        return helper()

    def helper():
        return 1
    """,
)


def test_every_cli_command_resolves_to_a_production_handler() -> None:
    graph, _ = _production()
    assert set(graph.roots) >= set(COMMANDS)
    for command in COMMANDS:
        symbol = graph.symbols[graph.roots[command]]
        assert symbol.kind is SymbolKind.FUNCTION, command


def test_every_production_callable_is_reachable_from_a_cli_root() -> None:
    graph, reached = _production()
    assert not orphans(graph, reached)


def test_no_enum_member_is_dead() -> None:
    graph, reached = _production()
    assert not dead_enum_members(graph, reached)


def test_call_graph_has_no_disconnected_component_of_callables() -> None:
    graph, reached = _production()
    live = reached.reached()
    disconnected = [
        record.qualname
        for record in callable_records(graph, reached)
        if record.qualname not in live
    ]
    assert not disconnected, disconnected


def test_synthetic_live_graph_has_no_orphans() -> None:
    graph, reached = _synthetic(CLI_MODULE, SERVICE_MODULE)
    assert not orphans(graph, reached)


@pytest.mark.parametrize(
    ("dead_source", "dead_name"),
    [
        ("def unused():\n    return 0\n", "app.dead.unused"),
        (
            "def a():\n    return b()\ndef b():\n    return 0\n",
            "app.dead.a",
        ),
        ("class Dead:\n    pass\n", "app.dead.Dead"),
        (
            "class Dead:\n    def method(self):\n        return 0\n",
            "app.dead.Dead.method",
        ),
        ("UNUSED_NAME = 3\n", "app.dead.UNUSED_NAME"),
        (
            "def a():\n    return b()\ndef b():\n    return c()\ndef c():\n    return 0\n",
            "app.dead.c",
        ),
    ],
)
def test_dead_code_shapes_are_detected(dead_source: str, dead_name: str) -> None:
    graph, reached = _synthetic(CLI_MODULE, SERVICE_MODULE, ("app.dead", dead_source))
    found = orphans(graph, reached)
    assert any(dead_name in line for line in found), found
    assert all("unreachable from CLI roots" in line for line in found)
    assert all("direct callers" in line for line in found)


@pytest.mark.parametrize(
    ("module", "source", "dead"),
    [
        (
            "app.dead",
            "class Dead:\n def outer(s):\n  return s.inner()\n def inner(s):\n  return 1\n",
            ("app.dead.Dead.outer", "app.dead.Dead.inner"),
        ),
        (
            "app.orphan_module",
            "def entry():\n    return leaf()\ndef leaf():\n    return 0\n",
            ("app.orphan_module.entry", "app.orphan_module.leaf"),
        ),
    ],
)
def test_code_reachable_only_from_dead_code_is_dead(
    module: str, source: str, dead: tuple[str, ...]
) -> None:
    graph, reached = _synthetic(CLI_MODULE, SERVICE_MODULE, (module, source))
    found = " ".join(orphans(graph, reached))
    assert all(name in found for name in dead), found


def test_unused_enum_members_and_unused_enum_are_detected() -> None:
    graph, reached = _synthetic(
        CLI_MODULE,
        (
            "app.service",
            """
            from enum import Enum
            from app.kinds import Kind

            def serve():
                return Kind.USED
            """,
        ),
        (
            "app.kinds",
            """
            from enum import Enum

            class Kind(Enum):
                USED = 1
                UNUSED = 2
            """,
        ),
    )
    assert any("Kind.UNUSED" in line for line in dead_enum_members(graph, reached))
    assert not any("Kind.USED" in line for line in dead_enum_members(graph, reached))


def test_dynamically_enumerated_enum_keeps_every_member_alive() -> None:
    graph, reached = _synthetic(
        CLI_MODULE,
        (
            "app.service",
            """
            from app.kinds import Kind

            def serve():
                return tuple(Kind)
            """,
        ),
        (
            "app.kinds",
            """
            from enum import Enum

            class Kind(Enum):
                A = 1
                B = 2
            """,
        ),
    )
    assert not dead_enum_members(graph, reached)


def test_registration_decorators_and_framework_overrides_are_live_by_semantic_rule() -> None:
    graph, reached = _synthetic(
        CLI_MODULE,
        (
            "app.service",
            """
            import io
            from pydantic import BaseModel, field_validator

            class Settings(BaseModel):
                value: int

                @field_validator("value")
                @classmethod
                def positive(cls, value):
                    return value

            class Reader(io.RawIOBase):
                def readable(self):
                    return True

            def serve():
                return Settings(value=1), Reader()
            """,
        ),
    )
    assert not orphans(graph, reached)


def test_framework_override_on_unreached_class_stays_dead() -> None:
    graph, reached = _synthetic(
        CLI_MODULE,
        SERVICE_MODULE,
        (
            "app.dead",
            """
            import io

            class Reader(io.RawIOBase):
                def readable(self):
                    return True
            """,
        ),
    )
    assert any("app.dead.Reader" in line for line in orphans(graph, reached))


def test_type_hint_only_enum_reference_does_not_keep_members_alive() -> None:
    graph, reached = _synthetic(
        CLI_MODULE,
        (
            "app.service",
            """
            from app.kinds import Kind

            def serve(kind: Kind) -> Kind:
                return kind
            """,
        ),
        (
            "app.kinds",
            """
            from enum import Enum

            class Kind(Enum):
                A = 1
            """,
        ),
    )
    assert any("Kind.A" in line for line in dead_enum_members(graph, reached))
