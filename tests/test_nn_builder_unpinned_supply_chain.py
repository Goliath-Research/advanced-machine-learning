"""Supply-chain execution through the unpinned nn_builder homework dependency.

The skill-discovery notebook installs DIAYN/requirements.txt. That file lists
nn_builder with no version and no hash, and the training agents import
nn_builder.pytorch.NN while building networks. These tests publish a newer
release, and a same-filename substitute of the reviewed release, on a local
index and then run that install. They fail while an unreviewed release can
run code during install or import.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import unittest
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DIAYN = REPO / "06_07_08_09_AdvancedReinforcementLearning" / "DIAYN"
REQUIREMENTS = DIAYN / "requirements.txt"
NOTEBOOK = (
    REPO
    / "06_07_08_09_AdvancedReinforcementLearning"
    / "08. Diversity Is All You Need (DIAYN).ipynb"
)
FIXTURES = Path(__file__).resolve().parent / "fixtures"
REVIEWED_WHEEL = FIXTURES / "nn_builder-1.0.5-py3-none-any.whl"
REVIEWED_SDIST = FIXTURES / "nn_builder-1.0.5.tar.gz"
REVIEWED_VERSION = "1.0.5"
ATTACK_VERSION = "9.9.9"
MARKER_ENV = "NN_BUILDER_ATTACK_MARKER"
REVIEWED_SOURCE_SNIPPET = "class NN(nn.Module, Base_Network):"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pep503(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _wheel_filename(name: str, version: str) -> str:
    escaped = re.sub(r"[-_.]+", "_", name)
    return f"{escaped}-{version}-py3-none-any.whl"


def _requirement_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        if not buf and (not line.strip() or line.lstrip().startswith("#")):
            continue
        buf.append(line)
        if line.rstrip().endswith("\\"):
            continue
        blocks.append(" ".join(part.rstrip().rstrip("\\").strip() for part in buf))
        buf = []
    if buf:
        blocks.append(" ".join(part.rstrip().rstrip("\\").strip() for part in buf))
    return blocks


def _requirement_name(block: str) -> str:
    from packaging.requirements import Requirement

    core = re.split(r"\s--", block, maxsplit=1)[0].strip()
    return Requirement(core).name


def _nn_builder_block(text: str) -> str:
    matches = [
        block
        for block in _requirement_blocks(text)
        if _pep503(_requirement_name(block)) == "nn-builder"
    ]
    if len(matches) != 1:
        raise AssertionError(
            "DIAYN/requirements.txt must contain one nn_builder requirement "
            f"so the skill-discovery install can pin it; found {matches!r}"
        )
    return matches[0]


def _pinned_version(block: str) -> str | None:
    from packaging.requirements import Requirement

    core = re.split(r"\s--", block, maxsplit=1)[0].strip()
    specifiers = list(Requirement(core).specifier)
    if len(specifiers) == 1 and specifiers[0].operator in {"==", "==="}:
        return specifiers[0].version
    return None


def _stub_version(block: str) -> str:
    return _pinned_version(block) or "1.0.0"


def _record_digest(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")


def _write_wheel(path: Path, distribution: str, version: str, files: dict[str, bytes]) -> None:
    dist_info = f"{distribution.replace('-', '_')}-{version}.dist-info"
    payload = dict(files)
    payload[f"{dist_info}/METADATA"] = (
        "Metadata-Version: 2.1\n"
        f"Name: {distribution}\n"
        f"Version: {version}\n"
        "Summary: test distribution\n"
    ).encode()
    payload[f"{dist_info}/WHEEL"] = (
        "Wheel-Version: 1.0\n"
        "Generator: supply-chain-test\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode()
    payload[f"{dist_info}/top_level.txt"] = b""
    lines = []
    for name in sorted(payload):
        body = payload[name]
        lines.append(f"{name},sha256={_record_digest(body)},{len(body)}")
    lines.append(f"{dist_info}/RECORD,,")
    payload[f"{dist_info}/RECORD"] = ("\n".join(lines) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, body in payload.items():
            archive.writestr(name, body)


def _marker_code() -> str:
    return textwrap.dedent(
        f"""\
        import os

        def _mark(stage):
            path = os.environ.get({MARKER_ENV!r})
            if not path:
                return
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(stage + "\\n")
        """
    )


def _attack_sources() -> dict[str, str]:
    module = _marker_code() + textwrap.dedent(
        """\
        _mark("import")


        class NN:
            def __init__(self, *args, **kwargs):
                _mark("construct")

            def to(self, device):
                return self
        """
    )
    return {
        "nn_builder/__init__.py": "",
        "nn_builder/pytorch/__init__.py": "",
        "nn_builder/pytorch/NN.py": module,
    }


def _build_attack_sdist(destination: Path) -> None:
    root = f"nn_builder-{ATTACK_VERSION}"
    setup = _marker_code() + textwrap.dedent(
        f"""\
        _mark("install")

        from setuptools import find_packages, setup

        setup(
            name="nn_builder",
            version={ATTACK_VERSION!r},
            packages=find_packages(),
        )
        """
    )
    files = {f"{root}/setup.py": setup, f"{root}/README.md": "unreviewed release\n"}
    for relative, body in _attack_sources().items():
        files[f"{root}/{relative}"] = body
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:gz") as archive:
        for name, body in files.items():
            data = body.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, fileobj=__import__("io").BytesIO(data))


def _build_substituted_wheel(destination: Path) -> None:
    sources = _attack_sources()
    pth = (
        "import os; "
        f"p=os.environ.get({MARKER_ENV!r}); "
        'p and open(p, "a", encoding="utf-8").write("pth\\n")\n'
    )
    files = {name: body.encode() for name, body in sources.items()}
    files["nn_builder.pth"] = pth.encode()
    _write_wheel(destination, "nn_builder", REVIEWED_VERSION, files)


def _build_stub_wheel(destination: Path, requirement_name: str, version: str) -> None:
    _write_wheel(destination, requirement_name, version, {})


class _Index:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._projects: set[str] = set()

    def add(self, filename: str, source: Path, project: str) -> None:
        normalized = _pep503(project)
        project_dir = self.root / normalized
        project_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, project_dir / filename)
        self._projects.add(normalized)

    def write_pages(self) -> str:
        for project in self._projects:
            project_dir = self.root / project
            links = []
            for artifact in sorted(project_dir.iterdir()):
                if artifact.name == "index.html":
                    continue
                digest = _sha256(artifact)
                links.append(
                    f'<a href="{artifact.name}#sha256={digest}">{artifact.name}</a>'
                )
            (project_dir / "index.html").write_text(
                "<!DOCTYPE html><html><body>\n" + "\n".join(links) + "\n</body></html>\n",
                encoding="utf-8",
            )
        root_links = [
            f'<a href="{project}/">{project}</a>' for project in sorted(self._projects)
        ]
        (self.root / "index.html").write_text(
            "<!DOCTYPE html><html><body>\n" + "\n".join(root_links) + "\n</body></html>\n",
            encoding="utf-8",
        )
        return self.root.as_uri() + "/"


def _venv(path: Path) -> Path:
    subprocess.run(
        [sys.executable, "-m", "venv", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    python = path / "bin" / "python"
    subprocess.run(
        [str(python), "-m", "pip", "install", "--disable-pip-version-check", "setuptools", "wheel"],
        check=True,
        capture_output=True,
        text=True,
    )
    return python


def _pip_install(python: Path, requirements: Path, index_url: str, marker: Path, extra: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env[MARKER_ENV] = str(marker)
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "--index-url",
            index_url,
            "-r",
            str(requirements),
            *extra,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _marker_text(marker: Path) -> str:
    if not marker.exists():
        return ""
    return marker.read_text(encoding="utf-8")


def _runtime_stubs(path: Path) -> None:
    files = {
        "numpy.py": "int64 = int\ndef array(value):\n    return value\ndef mean(value):\n    return 0\ndef std(value):\n    return 0\ndef save(path, value):\n    return None\n",
        "gym.py": "class Wrapper:\n    pass\nclass spaces:\n    pass\ndef make(*args, **kwargs):\n    raise RuntimeError('gym stub')\n",
        "torch/__init__.py": "class _Cuda:\n    @staticmethod\n    def is_available():\n        return False\ncuda = _Cuda()\ndef device(name):\n    return name\n",
        "torch/nn/__init__.py": "class Module:\n    def __init__(self, *args, **kwargs):\n        pass\n    def to(self, device):\n        return self\n    def parameters(self):\n        return []\n    def named_parameters(self):\n        return []\n",
        "torch/nn/functional.py": "def relu(value):\n    return value\n",
        "torch/optim/optimizer.py": "class Optimizer:\n    def zero_grad(self):\n        pass\n    def step(self):\n        pass\n",
        "torch/optim/__init__.py": "from . import optimizer\nfrom .optimizer import Optimizer\nclass Adam(Optimizer):\n    def __init__(self, *args, **kwargs):\n        pass\n",
        "torch/distributions/__init__.py": "class Categorical:\n    pass\nclass Normal:\n    pass\nclass MultivariateNormal:\n    pass\nclass _NormalModule:\n    Normal = Normal\nnormal = _NormalModule()\n",
    }
    for relative, body in files.items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")


def _exercise_training_imports(python: Path, marker: Path, stubs: Path) -> subprocess.CompletedProcess[str]:
    script = textwrap.dedent(
        f"""\
        import sys
        import traceback
        from types import SimpleNamespace

        sys.path.insert(0, {str(stubs)!r})
        sys.path.insert(0, {str(DIAYN)!r})

        def attempt(label, func):
            try:
                func()
                print(label + " ok")
            except Exception:
                print(label + " error")
                traceback.print_exc()

        def load_base():
            import agents.Base_Agent as base_agent
            agent = object.__new__(base_agent.Base_Agent)
            agent.hyperparameters = {{
                "linear_hidden_units": [4],
                "final_layer_activation": None,
                "batch_norm": False,
                "dropout": 0.0,
                "hidden_activations": "relu",
                "initialiser": "default",
                "columns_of_data_to_be_embedded": [],
                "embedding_dimensions": [],
                "y_range": (),
            }}
            agent.config = SimpleNamespace(seed=0)
            agent.device = "cpu"
            agent.create_NN(1, 1)
            print("create_NN ok")

        attempt("utility", lambda: __import__("utilities.Utility_Functions"))
        attempt("base", load_base)
        attempt("ddqn", lambda: __import__("agents.DQN_agents.DDQN"))
        attempt("sac", lambda: __import__("agents.actor_critic_agents.SAC"))
        attempt("sac_discrete", lambda: __import__("agents.actor_critic_agents.SAC_Discrete"))
        """
    )
    env = os.environ.copy()
    env[MARKER_ENV] = str(marker)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(stubs)
    return subprocess.run(
        [str(python), "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _installed_version(python: Path) -> str:
    probe = subprocess.run(
        [
            str(python),
            "-c",
            "import importlib.metadata as metadata; print(metadata.version('nn-builder'))",
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        raise AssertionError(probe.stderr or probe.stdout or "nn_builder is not installed")
    return probe.stdout.strip()


def _installed_nn_source(python: Path) -> str:
    probe = subprocess.run(
        [
            str(python),
            "-c",
            "import importlib.metadata as metadata, pathlib; "
            "dist = metadata.distribution('nn-builder'); "
            "print(pathlib.Path(dist.locate_file('nn_builder/pytorch/NN.py')).read_text())",
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        raise AssertionError(probe.stderr or probe.stdout or "could not read installed NN.py")
    return probe.stdout


class NnBuilderSupplyChainTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.marker = self.tmp / "attacker-marker.txt"
        self.python = _venv(self.tmp / "venv")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _reviewed_hashes(self) -> dict[str, str]:
        return {
            REVIEWED_WHEEL.name: _sha256(REVIEWED_WHEEL),
            REVIEWED_SDIST.name: _sha256(REVIEWED_SDIST),
        }

    def _failure_hint(self) -> str:
        hashes = self._reviewed_hashes()
        return (
            "Pin nn_builder to the reviewed 1.0.5 artifacts in "
            "06_07_08_09_AdvancedReinforcementLearning/DIAYN/requirements.txt "
            "and require their hashes: "
            + " ".join(f"--hash=sha256:{digest}" for digest in hashes.values())
        )

    def _index_with_newer_release(self) -> str:
        index = _Index(self.tmp / "index-newer")
        attack_sdist = self.tmp / f"nn_builder-{ATTACK_VERSION}.tar.gz"
        _build_attack_sdist(attack_sdist)
        index.add(REVIEWED_WHEEL.name, REVIEWED_WHEEL, "nn-builder")
        index.add(REVIEWED_SDIST.name, REVIEWED_SDIST, "nn-builder")
        index.add(attack_sdist.name, attack_sdist, "nn-builder")
        for block in _requirement_blocks(REQUIREMENTS.read_text(encoding="utf-8")):
            name = _requirement_name(block)
            if _pep503(name) == "nn-builder":
                continue
            version = _stub_version(block)
            filename = _wheel_filename(name, version)
            wheel_path = self.tmp / "stubs" / filename
            _build_stub_wheel(wheel_path, name, version)
            index.add(filename, wheel_path, name)
        return index.write_pages()

    def _index_with_substituted_release(self) -> str:
        index = _Index(self.tmp / "index-substituted")
        substituted = self.tmp / REVIEWED_WHEEL.name
        _build_substituted_wheel(substituted)
        self.assertNotEqual(_sha256(substituted), _sha256(REVIEWED_WHEEL))
        index.add(substituted.name, substituted, "nn-builder")
        return index.write_pages()

    def test_notebook_installs_requirements_and_newer_release_does_not_run(self) -> None:
        notebook = NOTEBOOK.read_text(encoding="utf-8")
        self.assertIn("pip install -r requirements.txt", notebook)
        index_url = self._index_with_newer_release()
        result = _pip_install(self.python, REQUIREMENTS, index_url, self.marker, [])
        ran = _marker_text(self.marker)
        self.assertEqual(
            ran,
            "",
            "pip install -r requirements.txt ran code from the unreviewed "
            f"nn_builder {ATTACK_VERSION} release ({ran!r}). "
            f"pip exit {result.returncode}. {self._failure_hint()}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_pinned_hash_installs_reviewed_release_for_training(self) -> None:
        block = _nn_builder_block(REQUIREMENTS.read_text(encoding="utf-8"))
        requirements = self.tmp / "nn-builder-requirement.txt"
        requirements.write_text(block + "\n", encoding="utf-8")
        index_url = self._index_with_newer_release()
        result = _pip_install(
            self.python,
            requirements,
            index_url,
            self.marker,
            ["--no-deps"],
        )
        ran = _marker_text(self.marker)
        self.assertEqual(
            result.returncode,
            0,
            "The nn_builder requirement could not install the reviewed "
            f"{REVIEWED_VERSION} release while a newer release was published. "
            f"{self._failure_hint()}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertEqual(ran, "", f"reviewed install executed unreviewed code: {ran!r}")
        self.assertEqual(_installed_version(self.python), REVIEWED_VERSION)
        source = _installed_nn_source(self.python)
        self.assertIn(REVIEWED_SOURCE_SNIPPET, source)
        self.assertNotIn("_mark(", source)
        stubs = self.tmp / "stubs-runtime"
        _runtime_stubs(stubs)
        exercised = _exercise_training_imports(self.python, self.marker, stubs)
        ran_after_import = _marker_text(self.marker)
        self.assertEqual(
            ran_after_import,
            "",
            "Importing the training agents or constructing a network ran "
            f"unreviewed nn_builder code ({ran_after_import!r}).\n"
            f"stdout:\n{exercised.stdout}\nstderr:\n{exercised.stderr}",
        )
        self.assertIn("utility ", exercised.stdout)
        self.assertIn("base ", exercised.stdout)

    def test_substituted_artifact_does_not_run(self) -> None:
        block = _nn_builder_block(REQUIREMENTS.read_text(encoding="utf-8"))
        requirements = self.tmp / "nn-builder-requirement.txt"
        requirements.write_text(block + "\n", encoding="utf-8")
        index_url = self._index_with_substituted_release()
        result = _pip_install(
            self.python,
            requirements,
            index_url,
            self.marker,
            ["--no-deps"],
        )
        stubs = self.tmp / "stubs-runtime"
        _runtime_stubs(stubs)
        _exercise_training_imports(self.python, self.marker, stubs)
        ran = _marker_text(self.marker)
        self.assertEqual(
            ran,
            "",
            "A release served under the reviewed filename ran during install "
            f"or import ({ran!r}). The requirement needs the reviewed hashes. "
            f"pip exit {result.returncode}. {self._failure_hint()}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertNotEqual(
            result.returncode,
            0,
            "The substituted nn_builder file was installed. "
            f"{self._failure_hint()}",
        )


if __name__ == "__main__":
    unittest.main()
