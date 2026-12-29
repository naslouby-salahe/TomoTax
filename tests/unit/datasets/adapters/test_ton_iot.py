import math

import numpy as np
import pytest

from tests.support.raw_data import HOST_CLASSES, write_hosts
from tomotax.datasets.adapters.ton_iot import load_ton_iot


def test_the_table_keeps_the_configured_columns_and_every_row() -> None:
    write_hosts(4)
    table = load_ton_iot()
    assert table.names.classes == HOST_CLASSES
    assert [column.name for column in table.names.categories] == ["proto", "service", "conn_state"]
    assert table.names.categories[0].values == ("tcp", "udp")
    assert table.measures.shape == (40, 8)
    assert table.measures.item(4, 1) == pytest.approx(math.log1p(100), rel=1e-6)
    assert np.bincount(table.classes).tolist() == [4] * 10
