import numpy as np

from tomotax.config import study_config
from tomotax.datasets.flows import CategoryColumn, FlowNames, FlowTable, compress, number_names
from tomotax.paths import raw_source
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassName,
    Dataset,
    OriginName,
    TonIotColumn,
)


@step
def load_ton_iot() -> FlowTable:
    import duckdb

    settings = study_config().datasets[Dataset.TON_IOT]
    with duckdb.connect() as db:
        db.execute("set variable source = ?", [raw_source(Dataset.TON_IOT).as_posix()])
        table = db.sql(
            "select * from read_csv(getvariable('source'), all_varchar = true, header = true)"
        ).fetchnumpy()
    measured = [np.asarray(table[name], dtype=np.float64) for name in settings.measures]
    named = [number_names(table[name]) for name in settings.categories]
    classes = number_names(table[TonIotColumn.CLASS])
    return FlowTable(
        names=FlowNames(
            measures=settings.measures,
            categories=tuple(
                CategoryColumn(name=name, values=column.names)
                for name, column in zip(settings.categories, named, strict=True)
            ),
            classes=tuple(map(ClassName, classes.names)),
            origins=(OriginName(Dataset.TON_IOT),),
        ),
        measures=compress(np.column_stack(measured)),
        categories=np.column_stack([column.numbers for column in named]),
        classes=classes.numbers,
        origins=np.zeros_like(classes.numbers),
    )
