# Changelog

## Unreleased

### Model loading, simulation and path handling

- `sdq.io.load_model` accepts `str` as well as `pathlib.Path` for `ckpt_path` and
  `project_path`. It also works when only `project_path`, `version` and `epoch` are
  given (`epoch` defaults to `"last"`); this previously raised `AttributeError`.
- `sdq.io.load_model` restores a custom `time_key` that is not auto-detected (for
  example `"day"`). It was previously lost on reload, and loading failed with
  `TypeError: only list-like objects are allowed to be passed to isin()` because
  `t0_idx` was `None`. The key is recovered from the saved `hparams.yaml` and is
  applied only if the column exists in the `adata` passed in.
- `FatePerturbationExperiment` accepts `str` for `save_path` and creates missing
  parent directories.
- **Behavior change:** `sdq.tl.simulate` now names the time column of the simulated
  data after `time_key` instead of always using `"t"`. The default for `time_key`
  is now `None` (previously `"Time point"`): it is inferred from `adata.obs`
  (`"t"`, `"Time point"`, ...) and falls back to `"t"`. Code that passes a custom
  `time_key`, or whose `adata` uses a `"Time point"` column, and reads
  `adata_sim.obs["t"]` must read that key instead. Pass the same `time_key` to
  downstream tools that default to `"t"` (`annotate_cell_fate`,
  `final_state_per_simulation`, and the plotting functions).
  `FatePerturbationExperiment` now forwards its `time_key` to `simulate` and
  `annotate_cell_fate`; a `time_key` other than `"t"` previously failed with
  `KeyError`.
- Simulated data can be written with `write_h5ad`: `sdq.tl.simulate` stores
  `adata_sim.uns["sim_idx"]` as a `numpy` array instead of a `pandas.Index`
  (whether `idx` is passed as a `pandas.Index`, a list or an array), and
  `annotate_gene_features` stores `uns["gene_ids"]` as an array instead of a
  `pandas.Series`; neither pandas type can be serialized. Code that calls Index
  or Series methods on these entries should wrap them (e.g.
  `pd.Index(adata_sim.uns["sim_idx"])`). `FatePerturbationExperiment` no longer
  deletes `sim_idx` before saving its simulations.
- **Behavior change:** `annotate_cell_fate` stores `adata_sim.uns["fate_counts"]` as
  a `pandas.DataFrame` (one row per fate, indexed by label, with a `count` column)
  instead of a dict. Fate labels containing `/` (e.g. `"Mono/Neu"`) previously made
  `write_h5ad` fail, because dict keys become HDF5 keys. Replace
  `uns["fate_counts"]["Monocyte"]` with `uns["fate_counts"].loc["Monocyte", "count"]`.
- `grouped_expression` (development module
  `scdiffeq.tools.dev._grouped_expression`, not exported) can now be imported
  and runs on anndata 0.12. It reads the `uns["gene_ids"]` array written by
  `annotate_gene_features`.

### Observation routing and fate-batch compatibility (#127)

- The configured growth-weight column now precedes all auxiliary observations
  in training batches, including when it appears later in `obs_keys`. Additional
  numeric observations no longer change normalized growth weights or the loss.
  Weight normalization no longer modifies the input batch.
- **Migration for custom batch consumers:** batches produced by scDiffEq use
  `[time, X, weights, *auxiliary_observations]`. The auxiliary columns retain
  their requested order after removing every occurrence of `weight_key`.
  Update custom positional consumers that relied on the old observation order.
- **Migration for direct fate-index callers:** use
  `BatchProcessor(batch, batch_idx, fate_bias=True)` (or
  `model.DiffEq.process_batch(batch, batch_idx, fate_bias=True)`) to access
  `F_idx`. Without this opt-in, `F_idx` returns `None`, even for four-item
  batches. All four built-in fate mixin consumers opt in explicitly.
- Fate-aware processing preserves the legacy `[time, X, weights, fate_idx]`
  layout and initial-time IDs, converted to integer strings for fate-table
  lookup. It now requires exactly four tensors and finite integer-valued IDs
  shaped `[batch_size, n_times, 1]`. Remove unrelated observations from
  `obs_keys` for fate-aware training. Extra tensors, missing IDs, fractional
  IDs, and multi-column categorical encodings now raise actionable errors
  instead of being silently ignored or coerced.
- `obs_keys` loads observations; it does not enable supervision, condition
  dynamics, or correct technical batch effects. Omitted annotations remain
  in `adata.obs`.

Categorical integration and its regression coverage remain pending
[torch-adata #20](https://github.com/mvinyard/torch-adata/issues/20).
This numeric tensor-routing fix can proceed independently; it neither fixes
categorical vocabulary alignment nor changes the torch-adata requirement.

## 1.1.5 (2026-11-04)

### Fixed-potential VAE training and model selection

Default model construction now supports input representations wider than the
default latent dimension of 50. The new
`LightningSDE_VAE_FixedPotential_RegularizedVelocityRatio` encodes the input,
integrates in latent space, and decodes the trajectory for distribution matching.
Velocity-ratio regularization is applied to latent drift and diffusion.

Fixed-potential VAE pretraining now updates encoder and decoder parameters.
`fit(pretrain_epochs=..., train_epochs=...)` runs reconstruction pretraining before
dynamics training; `fit` defaults to zero pretraining epochs. Training results can
change because pretraining previously returned a loss without optimizer updates.

### Fixed

- Repaired public pretraining setup, stage transitions, and validation with
  potential gradients; summed per-timepoint Sinkhorn losses before backward.
- Applied gradient clipping during manual VAE optimization and kept automatically
  computed scheduler step sizes positive for short training runs.
- Saved completed epoch counts in new VAE checkpoints to preserve the training
  stage when reloading.
- Corrected velocity-ratio diffusion norms for multiple Brownian dimensions and
  skipped ratio computation when enforcement is zero, including zero diffusion.
- Read H5AD cell/gene counts from nullable index encodings written by current
  AnnData/Pandas versions, without loading the index data.

### Added

- Unsupported model combinations now report the dimensions and settings that
  selected them, along with registered alternatives and their modeling effects.
- Model API guidance for dimension-dependent selection, pretraining, and
  discovering and inspecting registered classes.

The VAE training and model-selection changes were implemented in
[#124](https://github.com/scDiffEq/scDiffEq/pull/124) and
[#125](https://github.com/scDiffEq/scDiffEq/pull/125).

## 1.1.4 (2026-08-18)

### Training no longer crashes in a notebook on a multi-GPU machine

`fit` in a Jupyter or Colab kernel on a host with more than one GPU raised `RuntimeError: Cannot re-initialize CUDA in forked subprocess` ([#111](https://github.com/scDiffEq/scDiffEq/issues/111)).

The trainer config overwrote `devices` the caller passed with `torch.cuda.device_count()`, so any multi-GPU host selected DDP. Lightning launches DDP from a notebook by forking the kernel, and a forked process cannot re-initialize CUDA. Machine GPU count dictated success of the quickstart notebook.

`devices` argument now honored as passed. Multi-device training is capped to one device inside a notebook, with a warning saying so and pointing at running as a script. Lightning's fork-based launcher cannot do it. Outside a notebook the previous default is unchanged: `devices=None` still uses (and logs) all visible CUDA devices. Pin with `fit(devices=1)`.

### Fixed

- `devices` passed to `fit`, `train` or `pretrain` was overwritten by the GPU count, so a single-GPU run could not be requested on a multi-GPU host.
- `pretrain()` raised `TypeError: 'devices' selected with 'CPUAccelerator' should be an int > 0` on any machine without CUDA, since its documented `devices=None` default reached the Trainer unresolved.

## 1.1.3 (2026-08-17)

### Fixed

- A `weight_key` naming a column that is not in `adata.obs` now warns instead of silently filling it with 1 and training unweighted.
- `obs_keys` no longer leaks the weight key into models built later in the same session.
- `tools.simulate` now raises when the time span read from `adata` is a single point, instead of returning the input unintegrated.
- The `sim` trajectory id is now separator-delimited, so `z0_idx` and `sim_i` cannot concatenate into a key shared by two trajectories.

## 1.1.2 (2026-08-16)

### Declare the dependencies scdiffeq imports

`numpy`, `pandas`, `scipy`, `matplotlib`, `statsmodels`, `pyyaml` and `plotly` are imported at module scope but were never declared. They arrived transitively via scanpy, anndata and lightning. Declared to prevent a break.

Updated to `pydk 0.0.55`, which fixes a broken `pytz` import.

`plotly` was broken: `scdiffeq.plotting.potential_landscape` could not be imported after a clean install, since nothing else in the dependency tree provides plotly.

### Added

- An `optional` extra for integrations that are imported lazily, inside the functions that use them, so the package works without them until you use the corresponding feature: `umap-learn`, `pillow`, `ipython`, `psutil`, `wandb`.

## 1.1.1 (2026-08-15)

### Dataset downloads are working again

The Figshare download host began answering programmatic requests with an HTTP 202 web-application-firewall challenge and an empty body, which broke every dataset download. Downloads are now served from a Zenodo record and verified against its published md5 checksums:

**DOI: [10.5281/zenodo.21947161](https://doi.org/10.5281/zenodo.21947161)**

Figshare remains as a fallback via API endpoint rather than the blocked download host. A download that returns a challenge page, truncated body, or anything lacking the expected file signature is now rejected before it reaches the cache instead of failing later inside `anndata.read_h5ad`.

### Breaking and behavioural changes

- **`larry(variant="fate_prediction")` is deprecated**; use `variant="unprocessed"`. The old name still works and warns.

  Rename corrects a misleading name. Despite its upstream filename (`adata.Weinreb2020.in_vitro.gene_filtered.h5ad`), that object is the *unfiltered* input: 130,887 × 25,289 with no `X_pca` and a `use_genes` column to filter by. The default variant is the already-filtered one: 130,887 cells × 2,492 genes with a precomputed .obsm[`X_pca`].

- **Cache layout changed.** The raw download and the preprocessed result are now separate files (`_larry.raw.h5ad` and `larry.processed.h5ad`) rather than sharing one name. Existing caches are detected and renamed into the new layout automatically. Large, multi-GB files are not re-downloaded.

- **PCA is seeded** (`random_state=0`) in the `larry`, `human_hematopoiesis`, and `pancreatic_endocrinogenesis` loaders.

  This changes results relative to previous versions. Dimension reduction previously used an unseeded randomized SVD, so two runs on identical input produced different components. Results are now reproducible **going forward**, but the seeded basis does **not** reproduce the one distributed with the published analyses, which exists now only as a stored array. To use that exact basis, users should use the `X_pca` shipped inside the dataset.

- **`ipykernel` removed as a runtime dependency.** Moved to the `dev` extra; a plain install no longer pulls Jupyter machinery. `scikit-learn` and `h5py` are now declared explicitly. Both were already imported directly but only satisfied transitively.

### Fixed

- Preprocessing ran only on the download path, so an `.h5ad` already present on disk was returned raw, with no `X_pca`. Preprocessing is now driven by the processed file's absence or invalidity, so a dataset obtained by any route, including a manual download, is preprocessed on first use.
- The raw download and preprocessed result shared one path, so a preprocess that failed partway left a raw file where the processed one belonged and every later call silently returned it. Writes are now atomic, and a cached processed file is structurally validated and regenerated if invalid.
- `LARRYInVitroDataset.adata` returned `None` on its second access.
- The `cytotrace` flag was ignored unless `filter_genes` or `reduce_dimensions` was also set, and its two annotation CSVs were re-downloaded on every call.
- CytoTRACE annotations were merged with `pd.concat(axis=1)`, which took the union of the indexes: it lengthened `obs`/`var` when annotation keys were absent from the target, and duplicated columns when run twice. Partially covered annotations are now joined correctly, and a partially covered boolean column no longer produces an object column that cannot be written to `.h5ad`.
- Fitted `scaler`/`pca` models from different variants overwrote each other. The default variant keeps the documented `scaler.pkl` / `pca.pkl` names; others are namespaced.
- Non-default preprocessing flags now get their own cache file, so `reduce_dimensions=False` no longer poisons the default cache.
- `pancreatic_endocrinogenesis` passed a `url_prefix` argument the downloader does not accept, raising `TypeError`.

### Added

- `larry(force_preprocess=True)` regenerates the processed file from the cached raw file without re-downloading it.
- A test suite (`pytest`, new `test` extra) and a CI workflow that runs it on pull requests. Network-dependent tests are marked `slow` and excluded by default.
- `scripts/mirror_to_zenodo.py`, the maintainer tool that performs the Zenodo migration.
