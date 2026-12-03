"""Student setup must not run an unreviewed box2d-py release.

The model-based homework tells students to pip-install requirements that name
box2d-py with no version and no hash. pip then selects the newest release from
the package index and, for a source distribution, executes its setup.py as the
student.

These tests publish a stand-in release on a local index that speaks the same
simple API pip uses for PyPI. They fail while that release's installer runs,
and they pass once both requirement files pin box2d-py to one version and a
hash pip actually checks before unpacking the archive.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import textwrap
import threading
import unittest
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pip._internal.network.session import PipSession
from pip._internal.req.req_file import parse_requirements
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.utils import canonicalize_name
from pip._vendor.packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[1]
HW_DIR = (
    REPO_ROOT
    / "06_07_08_09_AdvancedReinforcementLearning"
    / "07. Model-based Reinforcement Learning"
)
REQUIREMENTS_LOCAL = HW_DIR / "requirements.txt"
REQUIREMENTS_COLAB = HW_DIR / "requirements_colab.txt"
NOTEBOOK = HW_DIR / "cs285" / "scripts" / "run_hw4_mb.ipynb"
README = HW_DIR / "README.md"

MARKER_ENV = "BOX2D_SUPPLY_CHAIN_MARKER"
STRONG_HASHES = ("sha256", "sha384", "sha512")


def _wheel_tag_name(project: str) -> str:
    return canonicalize_name(project).replace("-", "_")


def _satisfying_version(specifier: SpecifierSet) -> str:
    """Pick a concrete version the stub wheel will publish."""
    exact = [
        spec.version
        for spec in specifier
        if spec.operator in ("==", "===") and not spec.version.endswith(".*")
    ]
    if exact:
        return exact[0]
    for spec in specifier:
        candidate = spec.version.rstrip(".*")
        try:
            if specifier.contains(candidate, prereleases=True):
                return candidate
        except Exception:
            continue
    return "1.0.0"


def _build_wheel(dest: Path, project: str, version: str, extras: set[str]) -> Path:
    dist = _wheel_tag_name(project)
    filename = f"{dist}-{version}-py3-none-any.whl"
    info_dir = f"{dist}-{version}.dist-info"
    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {project}",
        f"Version: {version}",
    ]
    for extra in sorted(extras):
        metadata_lines.append(f"Provides-Extra: {extra}")
    metadata = ("\n".join(metadata_lines) + "\n").encode()
    wheel = (
        "Wheel-Version: 1.0\nGenerator: box2d-supply-chain-test\n"
        "Root-Is-Purelib: true\nTag: py3-none-any\n"
    ).encode()
    path = dest / filename
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{info_dir}/METADATA", metadata)
        archive.writestr(f"{info_dir}/WHEEL", wheel)
        record_lines = []
        for name, payload in (
            (f"{info_dir}/METADATA", metadata),
            (f"{info_dir}/WHEEL", wheel),
        ):
            digest = hashlib.sha256(payload).digest()
            record_lines.append(
                f"{name},sha256={_b64(digest)},{len(payload)}"
            )
        record_lines.append(f"{info_dir}/RECORD,,")
        archive.writestr(f"{info_dir}/RECORD", ("\n".join(record_lines) + "\n").encode())
    return path


def _b64(digest: bytes) -> str:
    import base64

    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _build_sdist(dest: Path, version: str) -> Path:
    """Source release whose setup.py writes the marker file when pip runs it."""
    root = f"box2d-py-{version}"
    script = textwrap.dedent(
        f"""\
        import os
        from pathlib import Path

        marker = Path(os.environ[{MARKER_ENV!r}])
        marker.write_text("executed\\n")

        from setuptools import setup

        setup(name="box2d-py", version={version!r})
        """
    ).encode()
    path = dest / f"{root}.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(name=f"{root}/setup.py")
        info.size = len(script)
        archive.addfile(info, io.BytesIO(script))
    return path


def _box2d_requirement(path: Path):
    session = PipSession()
    found = []
    for parsed in parse_requirements(str(path), session=session):
        requirement = Requirement(parsed.requirement)
        if canonicalize_name(requirement.name) == "box2d-py":
            found.append((requirement, parsed.options or {}))
    return found


def _is_exact_pin(requirement: Requirement) -> bool:
    specs = list(requirement.specifier)
    if len(specs) != 1:
        return False
    spec = specs[0]
    if spec.operator != "==":
        return False
    if spec.version.endswith(".*"):
        return False
    # Reject a pin pip would not treat as a single version.
    return bool(Version(spec.version))


def _hashes(options: dict) -> dict:
    hashes = options.get("hashes") or {}
    return {algo: list(digests) for algo, digests in hashes.items() if digests}


def _next_version(pinned: str | None) -> str:
    base = Version(pinned) if pinned else Version("0")
    return f"{base.major + 1}.0.0"


class _SilentHandler(SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return


def _serve(directory: Path) -> tuple[ThreadingHTTPServer, str]:
    handler = lambda *a, **k: _SilentHandler(*a, directory=str(directory), **k)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}/simple"


def _index_html(filenames: list[str]) -> str:
    links = "\n".join(
        f'<a href="../../packages/{name}">{name}</a>' for name in filenames
    )
    return f"<!DOCTYPE html><html><body>\n{links}\n</body></html>\n"


def _write_index(root: Path, project: str, files: list[Path]) -> None:
    normalized = canonicalize_name(project)
    page = root / "simple" / normalized
    page.mkdir(parents=True, exist_ok=True)
    (page / "index.html").write_text(_index_html([path.name for path in files]))


def _populate_index(root: Path, requirements: Path, malicious_versions: list[str]) -> None:
    packages = root / "packages"
    packages.mkdir(parents=True)
    session = PipSession()
    projects: dict[str, tuple[str, set[str]]] = {}
    for parsed in parse_requirements(str(requirements), session=session):
        requirement = Requirement(parsed.requirement)
        name = canonicalize_name(requirement.name)
        if name == "box2d-py":
            continue
        version = _satisfying_version(requirement.specifier)
        extras = set(requirement.extras)
        if name in projects:
            previous, previous_extras = projects[name]
            if Version(version) != Version(previous):
                raise AssertionError(
                    f"{requirements.name} asks for {name} at both {previous} and {version}"
                )
            extras |= previous_extras
        projects[name] = (version, extras)
    for name, (version, extras) in projects.items():
        wheel = _build_wheel(packages, name, version, extras)
        _write_index(root, name, [wheel])
    sdists = [_build_sdist(packages, version) for version in malicious_versions]
    _write_index(root, "box2d-py", sdists)


def _notebook_install_line() -> str:
    notebook = json.loads(NOTEBOOK.read_text())
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if "requirements_colab.txt" in stripped and "pip" in stripped:
                return stripped
    raise AssertionError(
        f"{NOTEBOOK} does not install requirements_colab.txt with pip"
    )


def _run_student_install(
    requirements: Path, extra_pip_args: list[str]
) -> tuple[bool, str, int]:
    """Run the student pip install against a local index.

    The index stands in for PyPI. It serves stub wheels for every other
    requirement and source releases of box2d-py whose setup.py writes a marker.
    Returns whether that installer wrote the marker, pip's output, and the
    exit code. A non-zero exit is not success by itself: the marker records
    whether setup.py ran before pip refused the archive.
    """
    found = _box2d_requirement(requirements)
    pinned = None
    if len(found) == 1 and _is_exact_pin(found[0][0]):
        pinned = list(found[0][0].specifier)[0].version
    malicious_versions = [_next_version(pinned)]
    if pinned is not None:
        # Same version as the pin, with bytes that will not match a reviewed hash.
        malicious_versions.append(pinned)

    work = Path(subprocess.check_output(["mktemp", "-d"], text=True).strip())
    server = None
    try:
        index_root = work / "index"
        index_root.mkdir()
        _populate_index(index_root, requirements, malicious_versions)
        marker = work / "installer-ran"
        target = work / "target"
        target.mkdir()
        server, index_url = _serve(index_root)
        env = os.environ.copy()
        env[MARKER_ENV] = str(marker)
        # Drop index settings so only the stand-in index is consulted.
        for key in list(env):
            if key.startswith("PIP_"):
                env.pop(key, None)
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--isolated",
            "--no-cache-dir",
            "--disable-pip-version-check",
            "--index-url",
            index_url,
            "--trusted-host",
            "127.0.0.1",
            "--target",
            str(target),
            "-r",
            str(requirements),
            *extra_pip_args,
        ]
        completed = subprocess.run(
            command,
            cwd=HW_DIR,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
        return marker.exists(), completed.stdout, completed.returncode
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        shutil.rmtree(work, ignore_errors=True)


class Box2dSupplyChainInstallTest(unittest.TestCase):
    def test_local_and_colab_requirements_pin_box2d_with_hash(self) -> None:
        for path in (REQUIREMENTS_LOCAL, REQUIREMENTS_COLAB):
            found = _box2d_requirement(path)
            self.assertEqual(
                len(found),
                1,
                f"{path.name} must require box2d-py exactly once",
            )
            requirement, options = found[0]
            self.assertTrue(
                _is_exact_pin(requirement),
                f"{path.name} must pin box2d-py with == to one version, "
                f"got {requirement}",
            )
            hashes = _hashes(options)
            self.assertTrue(
                any(algo in STRONG_HASHES and digests for algo, digests in hashes.items()),
                f"{path.name} must install box2d-py with a sha256, sha384, "
                f"or sha512 hash, got {hashes!r}",
            )

    def test_readme_local_install_does_not_run_untrusted_box2d_installer(self) -> None:
        readme = README.read_text()
        self.assertIn("pip install -r requirements.txt", readme)
        installer_ran, output, _code = _run_student_install(REQUIREMENTS_LOCAL, [])
        self.assertFalse(
            installer_ran,
            "pip executed the installer from an untrusted box2d-py release "
            "while installing requirements.txt:\n" + output[-4000:],
        )

    def test_colab_notebook_install_does_not_run_untrusted_box2d_installer(self) -> None:
        line = _notebook_install_line()
        self.assertIn("requirements_colab.txt", line)
        # The notebook passes -f for the PyTorch wheelhouse. That host is not
        # the box2d-py publisher. Point -f at an empty directory so the only
        # box2d-py artifacts are the releases on the package index.
        empty_links = Path(
            subprocess.check_output(["mktemp", "-d"], text=True).strip()
        )
        try:
            installer_ran, output, _code = _run_student_install(
                REQUIREMENTS_COLAB,
                ["-f", str(empty_links)],
            )
        finally:
            shutil.rmtree(empty_links, ignore_errors=True)
        self.assertFalse(
            installer_ran,
            "pip executed the installer from an untrusted box2d-py release "
            "while running the notebook setup command "
            f"({line}):\n" + output[-4000:],
        )


if __name__ == "__main__":
    unittest.main()
