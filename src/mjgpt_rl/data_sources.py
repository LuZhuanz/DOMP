from pathlib import Path


VALIDATION_MANIFEST = Path('out/val_manifest_70files.txt')


def excluded_games(extra=None):
    """Tenhou game filenames survive relocation of a dataset or converted slice."""
    paths = {Path(extra) if extra is not None else VALIDATION_MANIFEST}
    if VALIDATION_MANIFEST.exists():
        paths.add(VALIDATION_MANIFEST)
    return {Path(line.strip()).name for path in paths
            for line in path.read_text().splitlines() if line.strip()}
