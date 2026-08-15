from src.project_health_check import REQUIRED_PACKAGES, run_project_health_check


def test_health_check_matches_declared_environment():
    assert "jupyterlab" in REQUIRED_PACKAGES
    assert "notebook" not in REQUIRED_PACKAGES
    assert "seaborn" in REQUIRED_PACKAGES
    assert run_project_health_check() == "PASS"
