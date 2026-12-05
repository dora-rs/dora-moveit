"""Registers the ``dora`` marker for the conformance tests (also when they are collected from above this directory)."""


def pytest_configure(config):
    config.addinivalue_line("markers", "dora: runs real dora dataflows (needs dora 1.1.x on PATH or in the "
                                       "interpreter's environment); slow")
