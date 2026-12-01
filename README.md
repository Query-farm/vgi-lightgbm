<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">LightGBM Gradient Boosting in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-lightgbm/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-lightgbm/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-lightgbm/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-lightgbm?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/lightgbm/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-lightgbm</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://github.com/query-farm/vgi-python) worker that brings
[LightGBM](https://lightgbm.readthedocs.io/) into DuckDB/SQL: train gradient-boosted
models, persist them in a registry, predict over SQL tables, and interpret them
(feature importance + SHAP contributions) — all as SQL functions. LightGBM's
first-class **categorical-feature** support is exposed directly: string columns
become native categorical splits, no one-hot encoding required.

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/lightgbm/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'lightgbm' AS lightgbm (
  TYPE vgi,
  LOCATION 'uv run --with git+https://github.com/Query-farm/vgi-lightgbm@v0.2.0 https://raw.githubusercontent.com/Query-farm/vgi-lightgbm/v0.2.0/lightgbm_worker.py'
);

-- Load the built-in iris dataset.
SELECT * FROM lightgbm.main.iris LIMIT 5;

-- Fit a LightGBM classifier on iris, then predict with the fitted model.
SET VARIABLE iris_model = (
  SELECT model FROM lightgbm.main.fit(
    (SELECT * EXCLUDE (target_name) FROM lightgbm.main.iris),
    estimator := 'lgbm_classifier',
    target := 'target',
    id := 'sample_id'
  )
);
SELECT sample_id, prediction FROM lightgbm.main.predict(
  (SELECT * FROM lightgbm.main.iris),
  model := getvariable('iris_model'),
  id := 'sample_id'
) LIMIT 5;

-- Three-fold cross-validated accuracy of a LightGBM classifier on iris.
SELECT fold, score
FROM lightgbm.main.cross_val_score(
  (SELECT * EXCLUDE (target_name) FROM lightgbm.main.iris),
  estimator := 'lgbm_classifier',
  target := 'target',
  cv := 3
);
```

## Documentation

- **[Orchard: LightGBM Gradient Boosting](https://query.farm/products/orchard/connectors/lightgbm/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/lightgbm/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make check   # everything CI runs: lint, unit tests, SQL tests, metadata lint
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
