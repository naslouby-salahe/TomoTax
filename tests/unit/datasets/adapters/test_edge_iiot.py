import math

import numpy as np
import pytest

from tests.support.raw_data import write_edge
from tomotax.config import study_config
from tomotax.datasets.adapters.edge_iiot import load_edge_iiot
from tomotax.types import Dataset

IDENTIFYING_PREFIXES = (
    "frame.time", "ip.src", "ip.dst", "arp.src", "arp.dst", "tcp.payload", "tcp.options",
    "tcp.seq", "tcp.ack_raw", "tcp.checksum", "icmp.checksum", "http.file", "http.referer",
    "http.request.full_uri", "http.request.uri", "dns.qry.name", "mqtt.msg", "mqtt.topic",
    "Attack_label", "Attack_type",
)  # fmt: skip


def test_the_table_keeps_every_row_and_reads_text_as_zero() -> None:
    write_edge(4)
    table = load_edge_iiot()
    assert len(table.names.classes) == 15
    assert table.categories.shape == (60, 0)
    assert np.bincount(table.classes).tolist() == [4] * 15
    ports = table.measures[:, table.names.measures.index("tcp.srcport")]
    assert ports[:3].tolist() == pytest.approx([math.log1p(1000), 0, math.log1p(1002)])
    lengths = table.measures[:, table.names.measures.index("tcp.len")]
    assert lengths.max() == pytest.approx(math.log1p(1403))


def test_no_measure_identifies_a_host_or_a_payload() -> None:
    measures = study_config().datasets[Dataset.EDGE_IIOT].measures
    assert not [name for name in measures if name.startswith(IDENTIFYING_PREFIXES)]
