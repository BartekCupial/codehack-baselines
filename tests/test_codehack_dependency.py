import importlib


def test_codehack_dependency_is_importable():
    assert importlib.import_module("codehack") is not None
