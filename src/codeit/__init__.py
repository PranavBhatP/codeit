from importlib.metadata import version

# Read from the installed package metadata so pyproject.toml stays the only place
# the version is written down.
__version__ = version("codeit")
