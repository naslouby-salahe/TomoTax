# TomoTax

TomoTax trains an IoT malware detector from sites that label their traffic differently. A site with a few detailed labels works out how the other sites' coarser labels map to its own, combines their predictions, and trains one compact model that runs locally. Raw traffic stays at each site.

## Status

The default detector uses one exchange of peer trees, a locally adapted prior and Cauchy-weighted fusion. Development runs use seeds 0, 1 and 2. Seeds 201 through 215 remain reserved for confirmation.

Two optional variants in the components study, `tomotax_specialists` and `tomotax_full_distribution`, had mixed development results, so the default leaves them out. See the [research log](research_log.yml) for decisions on individual experiments.

## Publishing results

Run each complete study, then `make results`. It writes the tables and figures to `results/` and refuses to mix studies measured with different code, study settings or devices. Set `seed_group` in `configs/study.yaml` to choose between development and confirmation seeds.

## Reading the results

Each cell averages paired seeds for one dataset and label budget. The comparison CSV reports mean differences in the original units, counts of better and worse cells, and the range of means after dropping each dataset in turn. A blank range means only one dataset was available. This range measures sensitivity to dataset selection. Bootstrap intervals describe variation across seeds within a cell.

Sign-flip and signed-rank tests use one signed total per dataset, with Holm adjustment within each comparison family. With four datasets, even unanimous gains have a minimum two-sided p-value of 0.125 before adjustment. Additional label budgets or seeds cannot increase this dataset count.

## Use

The package needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Put the raw datasets under `data/raw`; `configs/study.yaml` lists the expected locations.

```bash
make setup
make doctor
```

`make check` runs every test and code check.

## License

MIT, see [`LICENSE`](LICENSE).
