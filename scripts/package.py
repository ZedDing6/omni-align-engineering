"""Package the source tree without weights, caches or training artifacts."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {".git", ".cache", "__pycache__", ".pytest_cache", "models", "outputs", "reports", "dist"}


def main():
    destination = ROOT / "dist/omni-align-engineering-v0.1.0.zip"
    destination.parent.mkdir(exist_ok=True)
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if path.is_file() and not any(part in EXCLUDE or part.endswith(".egg-info") for part in relative.parts):
                archive.write(path, Path("omni-align-engineering") / relative)
    print(destination)


if __name__ == "__main__":
    main()
