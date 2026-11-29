import pytest


@pytest.fixture(autouse=True)
def online_mode_by_default(monkeypatch):
    """Tests start in normal (online) mode even if the developer's shell has
    CAREERGRAPH_OFFLINE set, e.g. after running the browser tests. Offline tests set it themselves."""
    monkeypatch.delenv("CAREERGRAPH_OFFLINE", raising=False)
