# TomoTax

TomoTax trains an IoT malware detector from sites that label their traffic differently. A site with a few detailed labels works out how the other sites' coarser labels map to its own, combines their predictions, and trains one compact model that runs locally. Raw traffic stays at each site.

## Status

The default detector uses one exchange of peer trees, a locally adapted prior and Cauchy-weighted fusion. Development runs use seeds 0, 1 and 2. Seeds 201 through 215 remain reserved for confirmation.

The components study also evaluates `tomotax_specialists`. When several classes have the same estimated peer labels across folds, the recipient tests whether local classifiers can separate them. It applies the correction to uncertain student targets and discards the extra classifiers. The default stays unchanged because additional development checks showed mixed results.

The optional `tomotax_full_distribution` student keeps every teacher probability in one training row per flow. In eight lightweight development comparisons, it reduced teacher divergence and test log loss in every case. Macro-F1 improved in five cases and fell in three. See [the paired comparisons](docs/TomoTax.md#20-full-distribution-distillation).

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
