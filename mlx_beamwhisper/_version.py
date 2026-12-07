from importlib.metadata import PackageNotFoundError, version


try:
    __version__ = version("mlx_beamwhisper")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "unknown"
