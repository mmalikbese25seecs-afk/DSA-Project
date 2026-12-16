"""Build separate App Service releases for code and the immutable corpus."""
import argparse
import hashlib
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def make_corpus(out):
    import numpy as np
    import semantic_search as semantic

    with np.load(semantic.INDEX, allow_pickle=False) as cache:
        if cache["stamp"].item() != semantic.signature():
            raise SystemExit("Rebuild the semantic index before packaging.")
    paths = ["data/arxiv_cs_100k.jsonl", "index/dataset_offsets.json",
             "index/doc_metadata.json", "index/lexicon.json", "index/semantic.npz",
             "index/barrels/offsets.json"]
    paths.extend(f"index/barrels/barrel_{i:02}.bin" for i in range(16))
    archive = out / "corpus.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=4) as tar:
        for name in paths:
            tar.add(ROOT / name, arcname=name, recursive=False)
    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    (out / "corpus.sha256").write_text(digest, encoding="ascii")
    print("Corpus", archive.stat().st_size, digest)


def make_app(out):
    paths = [ROOT / "requirements.txt", ROOT / "azure" / "startup.sh"]
    paths.extend(sorted((ROOT / "src").glob("*.py")))
    paths.extend(p for p in sorted((ROOT / "frontend").rglob("*"))
                 if p.is_file() and not any(part.startswith(".") for part in p.relative_to(ROOT).parts))
    with zipfile.ZipFile(out / "app.zip", "w", zipfile.ZIP_DEFLATED) as release:
        for path in paths:
            release.write(path, path.relative_to(ROOT).as_posix())
    print("App", out / "app.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.corpus:
        make_corpus(args.output)
    make_app(args.output)
