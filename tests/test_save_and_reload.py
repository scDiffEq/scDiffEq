# tests/test_save_and_reload.py

"""Regression guards for saving simulations and reloading trained models.

Each of these failed while reloading a model trained on a custom time column
(``"day"``) and writing its simulations to ``.h5ad``: the time key was lost on
reload, pandas objects in ``uns`` could not be serialized, and fate labels
containing ``"/"`` became invalid HDF5 keys.
"""

# -- import packages: ---------------------------------------------------------
import pathlib

import anndata
import lightning
import numpy as np
import pandas as pd
import pytest
import sklearn.decomposition
import torch

import scdiffeq as sdq

# -- constants: ---------------------------------------------------------------
TIME_KEY = "day"
N_OBS, N_DIM = 90, 50


# -- helpers: -----------------------------------------------------------------
def _time_course(time_key: str = TIME_KEY) -> anndata.AnnData:
    """Three timepoints under a time column that is not auto-detected."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N_OBS, N_DIM)).astype(np.float32)
    obs = pd.DataFrame(
        {time_key: np.repeat([2.0, 4.0, 6.0], N_OBS // 3)},
        index=[str(i) for i in range(N_OBS)],
    )
    adata = anndata.AnnData(X=X, obs=obs)
    adata.obsm["X_pca"] = X
    return adata


def _simulated(states: list[str], time_key: str = "t") -> anndata.AnnData:
    """Two time steps per trajectory; the final state is given by ``states``."""
    n = len(states)
    obs = pd.DataFrame(
        {
            time_key: np.repeat([0.0, 1.0], n),
            "sim": np.tile([f"{i}-0" for i in range(n)], 2),
            "state": ["Undiff."] * n + states,
        },
        index=[str(i) for i in range(2 * n)],
    )
    return anndata.AnnData(X=np.zeros((2 * n, 2), dtype=np.float32), obs=obs)


def _round_trip(adata: anndata.AnnData, path: pathlib.Path) -> anndata.AnnData:
    adata.write_h5ad(path)
    return anndata.read_h5ad(path)


class _Stationary(lightning.LightningModule):
    """Holds every cell in place: enough to drive ``simulate`` without training."""

    def forward(self, Z0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return Z0[None].expand(len(t), -1, -1)


# -- fixtures: ----------------------------------------------------------------
@pytest.fixture(scope="module")
def trained_project(tmp_path_factory) -> pathlib.Path:
    """A one-epoch model trained on ``adata.obs["day"]``; returns its project."""
    working_dir = tmp_path_factory.mktemp("project")
    model = sdq.scDiffEq(
        adata=_time_course(),
        latent_dim=N_DIM,
        use_key="X_pca",
        time_key=TIME_KEY,
        mu_hidden=[8, 8],
        sigma_hidden=[4, 4],
        working_dir=str(working_dir),
        silent=True,
    )
    model.fit(
        train_epochs=1,
        accelerator="cpu",
        devices=1,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    return next(working_dir.rglob("version_0")).parent


@pytest.fixture
def allow_full_checkpoint_load(monkeypatch) -> None:
    # TODO: from_ckpt relies on torch.load's default, which is weights_only=True
    # since torch 2.6 and rejects the pickled optimizer in scDiffEq checkpoints.
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


# -- load_model: --------------------------------------------------------------
@pytest.mark.usefixtures("allow_full_checkpoint_load")
def test_load_model_from_str_project_path_without_epoch(trained_project):
    """``project_path`` + ``version`` is enough; the epoch defaults to "last"."""
    model = sdq.io.load_model(
        adata=_time_course(), project_path=str(trained_project), version=0
    )

    assert model.adata.uns["sdq_info"]["ckpt"] == "last"
    assert model.adata.uns["sdq_info"]["version"] == 0


@pytest.mark.usefixtures("allow_full_checkpoint_load")
def test_load_model_from_str_ckpt_path(trained_project):
    ckpt_path = trained_project / "version_0" / "checkpoints" / "last.ckpt"

    model = sdq.io.load_model(adata=_time_course(), ckpt_path=str(ckpt_path))

    assert model.adata.uns["sdq_info"]["project"] == trained_project.name


@pytest.mark.usefixtures("allow_full_checkpoint_load")
def test_load_model_restores_custom_time_key(trained_project):
    """``"day"`` is not auto-detected: without restoring it, t0_idx was None and
    loading raised ``TypeError: only list-like objects ... isin()``."""
    model = sdq.io.load_model(
        adata=_time_course(), project_path=trained_project, version=0
    )

    assert model._time_key == TIME_KEY


@pytest.mark.usefixtures("allow_full_checkpoint_load")
def test_load_model_ignores_saved_time_key_absent_from_adata(trained_project):
    """The saved key is only applied if the passed ``adata`` has that column."""
    model = sdq.io.load_model(
        adata=_time_course(time_key="Time point"),
        project_path=trained_project,
        version=0,
    )

    assert model._time_key is None
    assert "Time point" in model.adata.obs.columns


# -- simulate: ----------------------------------------------------------------
@pytest.mark.parametrize("time_key", [TIME_KEY, None], ids=["passed", "inferred"])
def test_simulate_names_time_column_after_time_key(time_key):
    adata = _time_course(time_key="Time point" if time_key is None else time_key)

    sim = sdq.tl.simulate(adata, diffeq=_Stationary(), time_key=time_key)

    expected = "Time point" if time_key is None else time_key
    assert expected in sim.obs.columns
    assert "t" not in sim.obs.columns


@pytest.mark.parametrize("as_type", [pd.Index, list, np.array])
def test_simulation_with_any_idx_type_writes_to_h5ad(as_type, tmp_path):
    """``uns["sim_idx"]`` used to be a pd.Index, which write_h5ad rejects."""
    adata = _time_course()
    idx = as_type(adata.obs.index[:3].tolist())

    sim = sdq.tl.simulate(adata, diffeq=_Stationary(), idx=idx, time_key=TIME_KEY)
    read = _round_trip(sim, tmp_path / "sim.h5ad")

    assert isinstance(sim.uns["sim_idx"], np.ndarray)
    np.testing.assert_array_equal(read.uns["sim_idx"], ["0", "1", "2"])


# -- annotate_cell_fate: ------------------------------------------------------
def test_fate_counts_with_slash_in_label_write_to_h5ad(tmp_path):
    """Dict keys become HDF5 keys, so a "Mono/Neu" fate broke write_h5ad."""
    sim = _simulated(["Mono/Neu", "Mono/Neu", "Ery"])

    sdq.tl.annotate_cell_fate(sim, state_key="state", silent=True)
    read = _round_trip(sim, tmp_path / "sim.h5ad")

    fate_counts = read.uns["fate_counts"]
    assert fate_counts.loc["Mono/Neu", "count"] == 2
    assert fate_counts.loc["Ery", "count"] == 1


# -- annotate_gene_features / grouped_expression: -----------------------------
@pytest.fixture
def sim_with_genes() -> anndata.AnnData:
    """A simulation annotated with gene names and inverted expression."""
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(6)]
    adata = anndata.AnnData(
        X=rng.normal(size=(20, len(genes))).astype(np.float32),
        var=pd.DataFrame({"gene_ids": genes}, index=[f"ENS{i}" for i in range(6)]),
    )
    PCA = sklearn.decomposition.PCA(n_components=2).fit(adata.X)

    sim = _simulated(["Mono", "Neu"])
    sdq.tl.annotate_gene_features(sim, adata, PCA=PCA, gene_id_key="gene_ids")
    return sim


def test_gene_ids_write_to_h5ad(sim_with_genes, tmp_path):
    """``uns["gene_ids"]`` used to be a pd.Series, which write_h5ad rejects."""
    read = _round_trip(sim_with_genes, tmp_path / "sim.h5ad")

    np.testing.assert_array_equal(read.uns["gene_ids"], [f"g{i}" for i in range(6)])


def test_grouped_expression_reads_gene_ids_array(sim_with_genes):
    from scdiffeq.tools.dev._grouped_expression import grouped_expression

    grouped = grouped_expression(
        sim_with_genes, gene_id="g0", groupby="state", use_key="X_gene"
    )

    assert set(grouped["g0"]) == {"Undiff.", "Mono", "Neu"}


# -- FatePerturbationExperiment: ----------------------------------------------
def test_fate_perturbation_experiment_with_custom_time_key(monkeypatch, tmp_path):
    """The time key reaches simulate *and* annotate_cell_fate (which defaults
    to "t"), and simulations are saved under a missing, str ``save_path``."""
    from scdiffeq.tools import _fate_perturbation_experiment as fpe

    def annotate_cell_state(adata_sim, obs_key, *args, **kwargs):
        adata_sim.obs[obs_key] = "Mono/Neu"

    monkeypatch.setattr(fpe, "annotate_cell_state", annotate_cell_state)

    adata = _time_course()
    adata.obsm["X_pca_prtb"] = adata.obsm["X_pca_ctrl"] = adata.obsm["X_pca"]
    adata.obs["replicate"] = np.arange(N_OBS) % 2
    save_path = tmp_path / "missing" / "parent"

    experiment = fpe.FatePerturbationExperiment(
        time_key=TIME_KEY, save_simulation=True, save_path=str(save_path)
    )
    experiment._adata_prtb = adata
    experiment._model = type("Model", (), {"DiffEq": _Stationary(), "kNN": None})
    # TODO: Simulation derives its step count from dt (0.1) even when t is
    # given, so t_sim must use that spacing.
    experiment._t_sim = torch.linspace(2.0, 6.0, 41)
    experiment._obs_key = "state"
    experiment._genes = ["Gata1"]

    ctrl, prtb = experiment.forward()

    assert (prtb.obs["fate"] == "Mono/Neu").all()
    assert len(ctrl) == N_OBS
    assert sorted(p.name for p in save_path.iterdir()) == [
        "adata.Gata1.ctrl.h5ad",
        "adata.Gata1.prtb.h5ad",
    ]
