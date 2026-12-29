# TomoTax

TomoTax trains an IoT malware detector from sites that label their traffic differently. A site with a few detailed labels works out how the other sites' coarser labels map to its own, combines their predictions, and trains one compact model that runs locally. Raw traffic stays at each site.

## Install

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The default configuration trains on a CUDA GPU. Set `device: cpu` in `configs/project.yaml` to run without one.

```bash
make setup
```

## Datasets

Download the datasets from their owners and place them under `data/raw`. `configs/datasets.yaml` gives the expected location of each file.

| Name | Source |
| --- | --- |
| `ton_iot` | [ToN_IoT, UNSW Canberra via IEEE DataPort](https://doi.org/10.21227/fesz-dm97) |
| `ciciot` | [CIC IoT Dataset 2023, Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iotdataset-2023.html) |
| `edge_iiot` | [Edge-IIoTset, IEEE DataPort](https://doi.org/10.21227/mbc1-1h68) |
| `nbaiot` | [N-BaIoT, UCI Machine Learning Repository](https://doi.org/10.24432/C5RC8J) |

## Run

| Command | Effect |
| --- | --- |
| `make doctor` | Check the data, the configuration and the device |
| `make data DATASET=ton_iot` | Prepare one dataset, or all without `DATASET` |
| `make experiment EXP=detection DATASET=ton_iot LABELS=10` | Run one study, optionally filtered |
| `make results STUDY=detection` | Write tables and figures to `results/` |
| `make campaign` | Resume every study and publish |
| `make smoke` | Run every command on small generated data |
| `make check` | Run every test and code check |

The studies are `detection`, `components`, `label_shift`, `taxonomies`, `prevalence` and `robustness`. Finished work is stored in `outputs/`, so an interrupted run continues where it stopped.

`fingerprints` in `configs/project.yaml` decides whether changed code invalidates stored results. With `bypass`, stored results are reused after a code change and every record is marked as development. Delete `outputs/` to measure again. Campaigns and publication results require `strict` for both measurement and reporting. Campaigns use the confirmation seed group.

## License

Cite this work with [CITATION.cff](CITATION.cff). MIT, see [LICENSE](LICENSE).
