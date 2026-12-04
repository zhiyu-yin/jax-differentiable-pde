"""Check the committed v1.0 archives and render release figures in isolation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
PRESERVATION = "docs/stage12_preservation.json"
ARTIFACT_AUDIT = "docs/stage12_artifact_audit.json"
PROVENANCE = "docs/final_figure_data.json"
PROVENANCE_REPORT = "docs/final_figure_provenance.md"


def git_file(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report_environment():
    import jax

    backend = jax.default_backend()
    print(f"Platform: {platform.platform()}")
    print(f"Python: {platform.python_version()}")
    print(f"JAX backend: {backend}; devices: {jax.devices()}")
    if backend != "cpu":
        raise SystemExit("The reproducibility check requires the JAX CPU backend.")


def verify_archives():
    release_manifest = git_file("v1.0", PRESERVATION)
    if git_file("HEAD", PRESERVATION) != release_manifest:
        raise SystemExit("The committed preservation manifest differs from v1.0.")
    manifest = json.loads(release_manifest)
    mismatches = [
        name for name, expected in manifest.items()
        if not (ROOT / name).is_file() or sha256(ROOT / name) != expected
    ]
    if mismatches:
        raise SystemExit(f"Preserved archive mismatch: {', '.join(mismatches)}")
    print(f"Preserved files: {len(manifest)}/{len(manifest)} SHA-256 matches",
          flush=True)


def compare_png(generated, reference):
    import numpy as np
    from PIL import Image

    with Image.open(generated, formats=["PNG"]) as image:
        image.verify()
    with Image.open(generated, formats=["PNG"]) as image:
        actual = image.convert("RGBA")
    with Image.open(reference, formats=["PNG"]) as image:
        original = image.convert("RGBA")

    # Normalize dimensions for this diagnostic when crop geometry changes.
    # Preserve both true dimensions in the report.
    aligned = actual
    if actual.size != original.size:
        aligned = actual.resize(original.size, Image.Resampling.BILINEAR)
    delta = np.abs(
        np.asarray(aligned, dtype=np.float32)
        - np.asarray(original, dtype=np.float32)
    )
    return f"PNG sizes {actual.size} vs {original.size}; normalized RGBA MAE {delta.mean() / 255:.6g}"


def verify_figures():
    release_provenance = json.loads(git_file("v1.0", PROVENANCE))
    stems = {entry["filename"] for entry in release_provenance}
    expected = {f"figures/{stem}.{suffix}" for stem in stems for suffix in ("png", "svg")}
    release_hashes = json.loads(git_file("v1.0", ARTIFACT_AUDIT))["sha256"]
    if len(release_provenance) != 10 or len(stems) != 10 or expected != release_hashes.keys():
        raise SystemExit("Expected ten figures in both formats in the v1.0 provenance and audit.")

    with TemporaryDirectory(prefix="jax-pde-repro-") as directory:
        destination = Path(directory)
        work = destination / "checkout"
        work.mkdir()
        tarball = destination / "checkout.tar"
        subprocess.run(["git", "archive", "-o", str(tarball), "HEAD"], cwd=ROOT, check=True)
        subprocess.run(["tar", "-xf", str(tarball), "-C", str(work)], check=True)

        references = destination / "release-figures"
        references.mkdir()
        for name, digest in sorted(release_hashes.items()):
            if sha256(work / name) != digest:
                raise SystemExit(f"Committed figure asset differs from v1.0: {name}")
            (work / name).replace(references / Path(name).name)
        (work / PROVENANCE).unlink()
        (work / PROVENANCE_REPORT).unlink()

        subprocess.run(
            [sys.executable, "-m", "experiments.final_figures"],
            cwd=work,
            env={**os.environ, "MPLCONFIGDIR": str(destination / "matplotlib")},
            check=True,
        )

        produced = {
            asset.relative_to(work).as_posix()
            for asset in (work / "figures").iterdir()
            if asset.suffix.lower() in {".png", ".svg"}
        }
        if produced != expected:
            raise SystemExit(
                f"Generated figure inventory mismatch. Missing: {sorted(expected - produced)}. "
                f"Unexpected: {sorted(produced - expected)}."
            )
        if json.loads((work / PROVENANCE).read_text(encoding="utf-8")) != release_provenance:
            raise SystemExit("Generated figure names or provenance differ from v1.0.")
        if (work / PROVENANCE_REPORT).read_bytes() != git_file("v1.0", PROVENANCE_REPORT):
            raise SystemExit("Generated figure provenance report differs from v1.0.")

        matches = 0
        for name, digest in sorted(release_hashes.items()):
            generated = work / name
            actual = sha256(generated)
            if generated.suffix == ".png":
                diagnostic = compare_png(generated, references / generated.name)
            else:
                svg = ET.parse(generated).getroot()
                if svg.tag != "{http://www.w3.org/2000/svg}svg" or not len(svg):
                    raise SystemExit(f"Expected a nonempty SVG document: {name}")
                diagnostic = f"SVG viewBox {svg.get('viewBox')}"
            if actual == digest:
                matches += 1
                print(f"{name}: exact SHA-256 match; {diagnostic}")
            else:
                print(f"{name}: SHA-256 differs; {diagnostic}")
                print(f"  release: {digest}\n  generated: {actual}")
        print("Figures: 10/10 names, 20/20 readable assets, provenance matches")
        print(f"Figure SHA-256: {matches}/20 exact, {20 - matches}/20 different")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["environment", "artifacts"])
    args = parser.parse_args()
    if args.check == "environment":
        report_environment()
    else:
        verify_archives()
        verify_figures()


if __name__ == "__main__":
    main()
