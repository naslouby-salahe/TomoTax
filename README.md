# TomoTax

TomoTax trains an IoT malware detector from sites that label their traffic differently. A site with a few detailed labels works out how the other sites' coarser labels map to its own, combines their predictions, and trains one compact model that runs locally. Raw traffic stays at each site.

## Status

The One-Shot Neural-Free Cauchy-KL TomoTax implementation (with local self-distilled prior adaptation and OOF-CV trust-weighted map refinement) is validated on development seeds `[0, 1, 2]` with `make check` passing. Confirmatory seeds remain untouched and no results have been published yet.

## Use

The package needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Put the raw datasets under `data/raw`; `configs/study.yaml` lists the expected locations.

```bash
make setup
make doctor
```

`make check` runs every test and code check.

## License

MIT, see [`LICENSE`](LICENSE).
