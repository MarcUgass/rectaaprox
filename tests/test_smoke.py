"""Smoke test: the packages are installed and importable."""


def test_import_rectapprox():
    import rectapprox

    assert rectapprox.__version__


def test_import_samplegen():
    import samplegen  # noqa: F401
