import numpy as np

from tomotax.config import study_config
from tomotax.datasets.flows import FlowNames, FlowTable, compress, number_names
from tomotax.paths import raw_source
from tomotax.runtime.logs import step
from tomotax.types import ClassName, Dataset, EdgeIiotColumn, OriginName


@step
def load_edge_iiot() -> FlowTable:
    import duckdb

    settings = study_config().datasets[Dataset.EDGE_IIOT]
    with duckdb.connect() as db:
        db.execute("set variable source = ?", [raw_source(Dataset.EDGE_IIOT).as_posix()])
        db.execute("set variable label = ?", [EdgeIiotColumn.CLASS])
        db.execute("set variable measures = ?", [settings.measures])
        table = db.sql("""
            select
                columns(name -> name = getvariable('label')),
                ifnull(try_cast(columns(name -> name in getvariable('measures')) as double), 0)
            from read_csv(getvariable('source'), all_varchar = true, header = true)
        """).fetchnumpy()
    classes = number_names(table[EdgeIiotColumn.CLASS])
    flows = len(classes.numbers)
    return FlowTable(
        names=FlowNames(
            measures=settings.measures,
            categories=(),
            classes=tuple(map(ClassName, classes.names)),
            origins=(OriginName(Dataset.EDGE_IIOT),),
        ),
        measures=compress(np.column_stack([table[name] for name in settings.measures])),
        categories=np.empty((flows, 0), dtype=np.int64),
        classes=classes.numbers,
        origins=np.zeros(flows, dtype=np.int64),
    )
