"""Utilities for optional third-party integrations."""

def setup():
    """Install optional third-party integrations."""
    from ..exthook import ExtensionImporter
    importer = ExtensionImporter(__name__)
    importer.install()


setup()
del setup
