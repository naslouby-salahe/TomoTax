import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from tests.support.workspace import change_study
from tomotax.paths import raw_source
from tomotax.types import Dataset

type Row = Mapping[str, str | float]

HOST_CLASSES = (
    "backdoor", "ddos", "dos", "injection", "mitm",
    "normal", "password", "ransomware", "scanning", "xss",
)  # fmt: skip
HOST_COLUMNS = (
    "\ufeffsrc_ip", "proto", "service", "duration", "src_bytes", "dst_bytes", "conn_state",
    "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes", "label", "type",
)  # fmt: skip


def write_table(path: Path, columns: Sequence[str], rows: Iterable[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="0")
        writer.writeheader()
        writer.writerows(rows)


def host_flow(position: int, number: int) -> Row:
    return {
        "\ufeffsrc_ip": "192.168.1.1",
        "proto": "tcp" if position % 2 else "udp",
        "service": ("-", "dns", "http")[position % 3],
        "conn_state": ("S0", "SF")[number % 2],
        "duration": round(position + number / 1000, 4),
        "src_bytes": position * 100 + number % 7,
        "dst_bytes": (position % 4) * 50 + number % 5,
        "src_pkts": position + 1,
        "type": HOST_CLASSES[position],
    }


def write_hosts(flows_per_class: int = 100, copies: int = 1) -> None:
    rows = [
        host_flow(position, number)
        for position in range(len(HOST_CLASSES))
        for number in range(flows_per_class)
        for _ in range(copies)
    ]
    source = raw_source(Dataset.TON_IOT)
    write_table(source, HOST_COLUMNS, rows)
    change_study("datasets", "ton_iot", "flows", value=len(rows))
