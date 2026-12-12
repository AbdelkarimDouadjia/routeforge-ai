import pytest
from fastapi.testclient import TestClient

from routeforge.api.app import create_app


def test_readiness_omits_local_path(tmp_path):
    app = create_app(warm_start=False, frozen=True, db_path=tmp_path / "private.sqlite3")
    try:
        body = TestClient(app).get("/ready").json()
        assert body["persistence"] == "sqlite"
        assert "private.sqlite3" not in str(body)
        assert not body["automatic_strategy_switching"]
        assert body["routing_mode"] == "frozen_price_aware"
    finally:
        app.state.rf.store.close()


def test_local_request_limits_precede_decision():
    app = create_app(warm_start=False)
    client = TestClient(app, headers={"X-API-Key": "rf-demo-user-key"})
    message = {"role": "user", "content": "test"}
    try:
        for update in ({"max_tokens": 65537}, {"messages": [message]*257}, {"temperature": -1}):
            body = {"messages": [message], **update}
            assert client.post("/v1/chat/completions", json=body).status_code == 422
        assert app.state.rf.store.count_decisions() == 0
    finally:
        app.state.rf.store.close()


def test_version_metadata_agree():
    import tomllib
    from pathlib import Path
    import routeforge
    from routeforge.api.app import app as module_app

    project = tomllib.loads(Path("pyproject.toml").read_text("utf8"))["project"]
    assert routeforge.__version__ == project["version"] == module_app.version == "0.3.0"
    client = TestClient(module_app)
    assert client.get("/health").json()["version"] == "0.3.0"
    assert client.get("/ready").json()["version"] == "0.3.0"


def test_module_app_used_by_docker_is_frozen():
    from routeforge.api.app import app as module_app

    body = TestClient(module_app).get("/ready").json()
    assert body["routing_mode"] == "frozen_price_aware"
    assert not body["automatic_strategy_switching"]


def test_cli_serve_defaults_to_frozen_loopback():
    from routeforge.cli import build_parser, serve_settings

    settings = serve_settings(build_parser().parse_args(["serve"]))
    assert settings["frozen"] is True
    research = serve_settings(build_parser().parse_args(["serve", "--research"]))
    assert research["frozen"] is False


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", "example.com"])
def test_cli_serve_refuses_non_loopback_without_override(host):
    from routeforge.cli import build_parser, serve_settings

    with pytest.raises(SystemExit, match="Refusing to bind"):
        serve_settings(build_parser().parse_args(["serve", "--host", host]))
    allowed = serve_settings(build_parser().parse_args(["serve", "--host", host, "--allow-non-loopback"]))
    assert allowed["frozen"] is True


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.0.0.2"])
def test_cli_serve_accepts_loopback(host):
    from routeforge.cli import build_parser, serve_settings

    assert serve_settings(build_parser().parse_args(["serve", "--host", host]))["frozen"] is True


@pytest.mark.parametrize("script", ["download_xroutebench", "download_routerbench"])
def test_dataset_downloads_use_immutable_revision(script):
    import importlib.util
    import re
    from pathlib import Path

    path = Path("scripts") / f"{script}.py"
    spec = importlib.util.spec_from_file_location(script, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert re.fullmatch(r"[0-9a-f]{40}", module.REVISION)
    assert module.DOWNLOAD_BASE.endswith("/resolve/" + module.REVISION)
    assert "/resolve/main" not in path.read_text("utf8").split("DOWNLOAD_BASE =", 1)[1].splitlines()[0]
