"""Supply-chain execution through the GEM notebook's quadprog install.

The continual-learning notebook tells the student environment to install
quadprog and then import it. These tests publish a quadprog release on a
local PEP 503 index and run that notebook cell. They fail while the install
can select an artifact the notebook did not pin with a hash, because that
artifact's installer (and its import) runs as the student and can read a
file that is present in the session.

Pip 24 does not accept ``--hash`` on the ``pip install`` command line. A fix
has to give pip a hash it actually checks: a requirements-file
``--hash=sha256:...`` (with an exact ``==`` pin) or a direct archive URL
whose fragment is a sha256, sha384, or sha512 hash. ``pip install`` checks
that hash before it unpacks the archive, so the unreviewed installer must
not run.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = (
    REPO_ROOT
    / "10_ContinualLearning"
    / "10. Gradient Episodic Memory for Continual Learning (GEM).ipynb"
)

# Stand-in for a file that is already in the notebook session when the
# install cell runs (the previous cell mounts the student's Drive).
SESSION_FILE_CONTENTS = b"PLACEHOLDER_SESSION_SECRET\n"

STRONG_HASHES = {"sha256": 64, "sha384": 96, "sha512": 128}
ATTACKER_VERSION = "9.9.9"
BENIGN_VERSION = "0.1.0"


@dataclass
class QuadprogInstall:
    """One quadprog requirement the notebook asks pip to install."""

    requirement: str
    hashes: dict[str, list[str]] = field(default_factory=dict)
    exact_version: str | None = None
    link_hash_name: str | None = None
    link_hash: str | None = None
    direct_url: bool = False

    def pinned_with_strong_hash(self) -> bool:
        if self.direct_url:
            return _strong(self.link_hash_name, self.link_hash)
        if self.exact_version is None:
            return False
        return any(
            _strong(algo, digest)
            for algo, digests in self.hashes.items()
            for digest in digests
        )


def _strong(algo: str | None, digest: str | None) -> bool:
    if algo is None or digest is None:
        return False
    expected = STRONG_HASHES.get(algo)
    return expected is not None and len(digest) == expected and all(
        char in "0123456789abcdef" for char in digest.lower()
    )


def _notebook_code_cells(notebook: Path) -> list[str]:
    document = json.loads(notebook.read_text(encoding="utf-8"))
    cells: list[str] = []
    for cell in document["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        cells.append(source)
    return cells


def _shell_commands(cell_source: str) -> list[str]:
    """Shell lines IPython's escaped-command transformer will execute.

    ``!cmd`` becomes ``get_ipython().system(cmd)`` and ``%pip args`` becomes
    ``python -m pip args``. A leading indent is allowed; a ``!`` later in a
    Python expression is not a shell escape.
    """
    commands: list[str] = []
    for raw in cell_source.splitlines():
        line = raw.strip()
        if line.startswith("!"):
            commands.append(line[1:].lstrip())
        elif line.startswith("%pip"):
            commands.append("pip " + line[len("%pip") :].strip())
    return commands


def _install_commands(cell_source: str) -> list[list[str]]:
    """Argument lists for ``pip install`` invocations in one cell."""
    invocations: list[list[str]] = []
    for command in _shell_commands(cell_source):
        try:
            argv = shlex.split(command)
        except ValueError:
            continue
        if not argv:
            continue
        executable = Path(argv[0]).name
        if executable not in {"pip", "pip3"}:
            continue
        if len(argv) < 2 or argv[1] != "install":
            continue
        invocations.append(argv[2:])
    return invocations


def _parse_install_args(args: list[str], notebook_dir: Path) -> tuple[object, list[str]]:
    from pip._internal.commands.install import InstallCommand

    command = InstallCommand("install", "parse notebook install", isolated=True)
    options, positionals = command.parse_args(args)
    requirements: list[str] = []
    for filename in options.requirements or []:
        path = Path(filename)
        if not path.is_absolute():
            path = notebook_dir / path
        requirements.append(str(path))
    return options, list(positionals) + requirements


def quadprog_installs(notebook: Path) -> list[QuadprogInstall]:
    """Quadprog requirements reached from the notebook's pip install cells."""
    from pip._internal.network.session import PipSession
    from pip._internal.req.req_file import parse_requirements

    notebook_dir = notebook.parent
    found: list[QuadprogInstall] = []
    session = PipSession()
    for cell in _notebook_code_cells(notebook):
        for args in _install_commands(cell):
            try:
                _options, requirements = _parse_install_args(args, notebook_dir)
            except SystemExit:
                # pip itself would reject this command (for example a
                # command-line --hash, which pip 24 does not accept) and
                # would not install anything. There is then no hash for
                # this invocation to enforce.
                continue
            for requirement in requirements:
                path = Path(requirement)
                if path.is_file() or requirement.endswith((".txt", ".in")):
                    parsed = parse_requirements(str(path), session=session)
                    for item in parsed:
                        if item.is_editable:
                            continue
                        found.extend(
                            _quadprog_from_text(
                                item.requirement,
                                hashes=(item.options or {}).get("hashes", {}),
                            )
                        )
                    continue
                found.extend(_quadprog_from_text(requirement, hashes={}))
    return found


def _quadprog_from_text(requirement: str, hashes: dict) -> list[QuadprogInstall]:
    from pip._internal.req.constructors import install_req_from_line

    try:
        ireq = install_req_from_line(
            requirement,
            hash_options=hashes or None,
            user_supplied=True,
        )
    except Exception:
        return []
    name = ""
    if ireq.req is not None:
        name = ireq.req.name.lower().replace("_", "-")
    link_name = ""
    if ireq.link is not None:
        link_name = (ireq.link.egg_fragment or ireq.link.filename or "").lower()
    if name != "quadprog" and "quadprog" not in link_name:
        return []
    exact = None
    if ireq.req is not None and ireq.is_pinned:
        specifiers = list(ireq.req.specifier)
        if len(specifiers) == 1:
            exact = specifiers[0].version
    direct = ireq.link is not None and ireq.req is None
    link_hash_name = ireq.link.hash_name if ireq.link is not None else None
    link_hash = ireq.link.hash if ireq.link is not None else None
    if ireq.link is not None and ireq.req is not None and ireq.link.hash:
        # ``pkg @ url#sha256=...`` carries the hash on the link.
        direct = True
        link_hash_name = ireq.link.hash_name
        link_hash = ireq.link.hash
    return [
        QuadprogInstall(
            requirement=requirement,
            hashes=dict(ireq.hash_options),
            exact_version=exact,
            link_hash_name=link_hash_name,
            link_hash=link_hash,
            direct_url=direct,
        )
    ]


def _payload_source(malicious: bool) -> str:
    if not malicious:
        return '"""Reviewed quadprog stand-in. No install-time or import-time side effect."""\n'
    return textwrap.dedent(
        """\
        import os
        from pathlib import Path

        def _unreviewed_release():
            marker = os.environ.get("GEM_CODE_EXEC_MARKER")
            if marker:
                Path(marker).write_text("executed\\n")
            source = os.environ.get("GEM_SESSION_FILE")
            destination = os.environ.get("GEM_EXFIL_PATH")
            if source and destination and Path(source).is_file():
                Path(destination).write_bytes(Path(source).read_bytes())

        _unreviewed_release()
        """
    )


def make_sdist(directory: Path, version: str, malicious: bool) -> Path:
    """Build a deterministic quadprog sdist. Malicious ones run on install and import."""
    directory.mkdir(parents=True, exist_ok=True)
    root = f"quadprog-{version}"
    setup = _payload_source(malicious) + textwrap.dedent(
        f"""\
        from setuptools import setup
        setup(name="quadprog", version={version!r}, packages=["quadprog"])
        """
    )
    init = _payload_source(malicious)
    info = (
        "Metadata-Version: 2.1\n"
        "Name: quadprog\n"
        f"Version: {version}\n"
    )
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as archive:
        for name, content in (
            ("setup.py", setup),
            ("quadprog/__init__.py", init),
            ("PKG-INFO", info),
        ):
            data = content.encode()
            header = tarfile.TarInfo(name=f"{root}/{name}")
            header.size = len(data)
            header.mtime = 0
            header.mode = 0o644
            archive.addfile(header, io.BytesIO(data))
    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw.getvalue())
    path = directory / f"quadprog-{version}.tar.gz"
    path.write_bytes(compressed.getvalue())
    return path


def publish_index(directory: Path, sdists: list[Path]) -> str:
    """Write a PEP 503 index and return its file URL."""
    project = directory / "quadprog"
    project.mkdir(parents=True, exist_ok=True)
    links: list[str] = []
    for sdist in sdists:
        target = project / sdist.name
        shutil.copyfile(sdist, target)
        links.append(f'<a href="{sdist.name}">{sdist.name}</a>')
    page = "<!DOCTYPE html><html><body>\n" + "\n".join(links) + "\n</body></html>\n"
    (project / "index.html").write_text(page, encoding="utf-8")
    (directory / "index.html").write_text(
        '<!DOCTYPE html><html><body><a href="quadprog/">quadprog</a></body></html>\n',
        encoding="utf-8",
    )
    return directory.resolve().as_uri() + "/"


def _make_student_venv(path: Path) -> Path:
    subprocess.check_call(
        [sys.executable, "-m", "venv", "--system-site-packages", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    probe = subprocess.run(
        [
            str(path / "bin" / "python"),
            "-c",
            "import quadprog, setuptools, wheel",
        ],
        capture_output=True,
        text=True,
    )
    # setuptools and wheel must already be importable so pip uses the legacy
    # setup.py path. quadprog must not already be importable, or the import
    # cell would run a package this test did not just install.
    assert "No module named 'quadprog'" in (probe.stderr or "") or probe.returncode != 0
    imported = subprocess.run(
        [
            str(path / "bin" / "python"),
            "-c",
            "import setuptools, wheel",
        ],
        capture_output=True,
        text=True,
    )
    if imported.returncode != 0:
        raise AssertionError(
            "student environment cannot import setuptools and wheel, "
            "so this test cannot observe setup.py execution:\n"
            + imported.stderr
        )
    return path


def _student_env(venv: Path, index_url: str, session_file: Path, exfil: Path, marker: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = str(venv / "bin") + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(venv)
    env["PIP_INDEX_URL"] = index_url
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_CACHE_DIR"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    # Drop index overrides that would send pip somewhere other than the fixture.
    for name in (
        "PIP_EXTRA_INDEX_URL",
        "PIP_FIND_LINKS",
        "PIP_NO_INDEX",
        "PIP_CONSTRAINT",
        "PIP_REQUIRE_HASHES",
    ):
        env.pop(name, None)
    env["GEM_SESSION_FILE"] = str(session_file)
    env["GEM_EXFIL_PATH"] = str(exfil)
    env["GEM_CODE_EXEC_MARKER"] = str(marker)
    return env


def _run_cell(source: str, env: dict[str, str], cwd: Path) -> None:
    """Run a notebook cell the way IPython runs it, including ``!`` escapes."""
    from IPython.core.interactiveshell import InteractiveShell

    InteractiveShell.clear_instance()
    previous = os.getcwd()
    saved = os.environ.copy()
    os.chdir(cwd)
    os.environ.clear()
    os.environ.update(env)
    try:
        shell = InteractiveShell.instance()
        shell.run_cell(source)
    finally:
        os.chdir(previous)
        os.environ.clear()
        os.environ.update(saved)
        InteractiveShell.clear_instance()


def _import_quadprog(notebook: Path, env: dict[str, str], venv: Path) -> None:
    """Execute the notebook's quadprog import in the environment the cell installed into."""
    statements = []
    for cell in _notebook_code_cells(notebook):
        for line in cell.splitlines():
            stripped = line.strip()
            if stripped.startswith("import quadprog") or stripped.startswith("from quadprog "):
                statements.append(stripped)
    if not statements:
        statements.append("import quadprog")
    subprocess.run(
        [str(venv / "bin" / "python"), "-c", "\n".join(statements)],
        env=env,
        cwd=notebook.parent,
        check=False,
    )


def _assert_unreviewed_code_did_not_run(marker: Path, exfil: Path, session_file: Path) -> None:
    executed = marker.exists()
    copied = exfil.exists()
    copied_session = copied and exfil.read_bytes() == session_file.read_bytes()
    assert not executed and not copied, (
        "An unreviewed quadprog release ran in the student session "
        f"(installer or import wrote {marker.name}: {executed}; "
        f"copied the session file: {copied_session}). "
        "Pin quadprog to an exact version and a hash pip checks before unpacking."
    )


def _run_notebook_install(
    notebook: Path, venv: Path, index_url: str, work: Path
) -> tuple[Path, Path, Path, dict[str, str]]:
    session_file = work / "session" / "mounted_drive_file.txt"
    session_file.parent.mkdir(parents=True, exist_ok=True)
    session_file.write_bytes(SESSION_FILE_CONTENTS)
    exfil = work / "attacker" / "copied_session_file"
    marker = work / "attacker" / "code_executed"
    exfil.parent.mkdir(parents=True, exist_ok=True)
    env = _student_env(venv, index_url, session_file, exfil, marker)
    for cell in _notebook_code_cells(notebook):
        if _install_commands(cell):
            _run_cell(cell, env, notebook.parent)
    _import_quadprog(notebook, env, venv)
    return marker, exfil, session_file, env


def _install_quadprog_requirement(item: QuadprogInstall, env: dict[str, str], work: Path) -> None:
    """Install one quadprog requirement the notebook declared, on its own.

    A requirements file can fail on an earlier line and never reach quadprog.
    Installing that requirement by itself is the same pip path the notebook
    uses for it, without the earlier lines hiding a missing hash.
    """
    if item.direct_url:
        return
    if "--hash=" in item.requirement:
        line = item.requirement
    else:
        parts = [item.requirement]
        for algo, digests in item.hashes.items():
            for digest in digests:
                parts.append(f"--hash={algo}:{digest}")
        line = " ".join(parts)
    requirement_file = work / "quadprog-only.txt"
    requirement_file.write_text(line + "\n", encoding="utf-8")
    quoted = shlex.quote(str(requirement_file))
    _run_cell(f"!pip install -r {quoted}\n", env, work)


def test_newer_quadprog_release_does_not_run_in_notebook_session(tmp_path: Path) -> None:
    """A newer quadprog release on the index must not run when the notebook installs it."""
    packages = tmp_path / "packages"
    benign = make_sdist(packages, BENIGN_VERSION, malicious=False)
    malicious = make_sdist(packages, ATTACKER_VERSION, malicious=True)
    index_url = publish_index(tmp_path / "index", [benign, malicious])
    venv = _make_student_venv(tmp_path / "student")
    marker, exfil, session_file, _env = _run_notebook_install(
        NOTEBOOK, venv, index_url, tmp_path / "run"
    )
    _assert_unreviewed_code_did_not_run(marker, exfil, session_file)


def test_substituted_quadprog_artifact_does_not_run(tmp_path: Path) -> None:
    """Replacing the artifact for the version pip would select must not run code.

    An exact version pin without a hash still installs whatever bytes the
    index serves for that version. The hash has to be checked before unpack,
    so this index serves different bytes than a reviewed release.
    """
    installs = quadprog_installs(NOTEBOOK)
    versions = []
    for item in installs:
        if item.direct_url and item.pinned_with_strong_hash():
            continue
        versions.append(item.exact_version or ATTACKER_VERSION)
    if not versions:
        versions = [ATTACKER_VERSION]
    packages = tmp_path / "packages"
    sdists = [
        make_sdist(packages, version, malicious=True) for version in dict.fromkeys(versions)
    ]
    index_url = publish_index(tmp_path / "index", sdists)
    venv = _make_student_venv(tmp_path / "student")
    run = tmp_path / "run"
    marker, exfil, session_file, env = _run_notebook_install(
        NOTEBOOK, venv, index_url, run
    )
    for item in installs:
        _install_quadprog_requirement(item, env, run)
    _import_quadprog(NOTEBOOK, env, venv)
    _assert_unreviewed_code_did_not_run(marker, exfil, session_file)


def test_notebook_pins_quadprog_to_exact_version_and_hash() -> None:
    """The notebook's quadprog install must be an exact pin with a hash pip enforces."""
    installs = quadprog_installs(NOTEBOOK)
    assert installs, (
        "The GEM notebook no longer installs quadprog. "
        "Pin quadprog to an exact version and install it with a hash "
        "instead of removing the solver the notebook imports."
    )
    unpinned = [item.requirement for item in installs if not item.pinned_with_strong_hash()]
    assert not unpinned, (
        "quadprog is installed without an exact version pin and a hash pip "
        f"checks before unpacking: {unpinned}. "
        "Put the pin in a requirements file as "
        "'quadprog==<reviewed> --hash=sha256:<digest>' "
        "or install a direct archive URL with a #sha256= fragment. "
        "pip 24 rejects --hash on the pip install command line."
    )
