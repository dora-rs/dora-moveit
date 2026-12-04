"""Shared by tools/conformance/tests and tools/conformance/arm_l1/tests (when collected from above arm_l1, whose own
pytest.ini registers the marker only when it is the rootdir)."""


def pytest_configure(config):
    config.addinivalue_line("markers", "dora: runs real dora dataflows (needs dora 1.1.x on PATH or in the "
                                       "interpreter's environment); slow")
