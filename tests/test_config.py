from conftest import ROOT
from ship_of_theseus.config import ROOT as PACKAGE_ROOT
from ship_of_theseus.config import load_config


def test_config_resolves_paths_against_the_repository_root():
    assert PACKAGE_ROOT == ROOT
    cfg = load_config()
    assert cfg["seed"] == 6120
    assert cfg["paths"]["derived"] == ROOT / "data" / "derived"
    assert cfg["paths"]["results"] == ROOT / "results"
    assert cfg["paths"]["sot"].is_relative_to(ROOT)
    assert cfg["paths"]["corpus_src"].resolve() == (ROOT.parent / "Ship_of_theseus_paraphrased_copus").resolve()


def test_every_experiment_has_a_results_folder():
    for name in ("rq1_decay", "rq2_attribution", "rq3_fingerprints", "round_trip_translation", "translation_pilot"):
        assert (ROOT / "experiments" / name).is_dir()
        assert (ROOT / "results" / name).is_dir()
