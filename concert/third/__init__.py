"""Utilities for optional third-party integrations."""

from ..exthook import ExtensionImporter


def setup():
    """Install optional third-party integrations."""
    importer = ExtensionImporter(__name__)
    importer.install()


setup()
del setup
