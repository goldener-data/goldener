from collections.abc import Iterator

import pytest
from pixeltable_pgserver import get_server


@pytest.fixture(scope="session", autouse=True)
def isolated_pixeltable(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Use a private PixelTable home and remove its database after the session."""
    home = tmp_path_factory.mktemp("pixeltable")
    pgdata = home / "pgdata"

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("PIXELTABLE_HOME", str(home))
        monkeypatch.setenv("PIXELTABLE_CONFIG", str(home / "config.toml"))
        monkeypatch.setenv("PIXELTABLE_PGDATA", str(pgdata))
        monkeypatch.delenv("PIXELTABLE_DB_CONNECT_STR", raising=False)

        try:
            yield
        finally:
            if (pgdata / "postmaster.pid").is_file():
                # PixelTable's cached server is created with cleanup disabled.
                server = get_server(pgdata)
                server.cleanup_mode = "delete"
                server.cleanup()
