from cyscan import paths


def test_repo_root_contains_pyproject():
    # Proves the root finder landed on the real project folder.
    assert (paths.REPO_ROOT / "pyproject.toml").is_file()


def test_workspace_defaults_to_folder_inside_repo(monkeypatch):
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    assert paths.workspace_root() == paths.REPO_ROOT / "cyscan_workspace"


def test_env_var_overrides_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.workspace_root() == tmp_path.resolve()
    assert paths.runs_dir() == tmp_path.resolve() / "runs"


def test_ensure_workspace_creates_all_folders(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "ws"))
    paths.ensure_workspace()
    for name in ("data/videos", "models", "runs", "temp", "cache"):
        assert (tmp_path / "ws" / name).is_dir()


def test_paths_do_not_depend_on_working_directory(monkeypatch, tmp_path):
    before = paths.configs_dir()
    monkeypatch.chdir(tmp_path)  
    assert paths.configs_dir() == before
    assert (paths.configs_dir() / "default.yaml").is_file()