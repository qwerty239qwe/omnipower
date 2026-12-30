"""Build the package, look inside both archives, and try the wheel in a clean environment.

    uv run python validation/check_package.py
"""

import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

root = Path(__file__).parents[1]
modules = {f.relative_to(root / "src").as_posix() for f in (root / "src/omnipower").rglob("*")
           if f.is_file() and f.suffix != ".pyc"}
with tempfile.TemporaryDirectory() as folder:
    subprocess.run(["uv", "build", "--out-dir", folder], cwd=root, check=True)
    (wheel,), (source,) = Path(folder).glob("*.whl"), Path(folder).glob("*.tar.gz")
    inside = set(zipfile.ZipFile(wheel).namelist())
    assert {f for f in inside if ".dist-info/" not in f} == modules, inside
    assert any(f.endswith(".dist-info/licenses/LICENSE") for f in inside), inside
    with tarfile.open(source) as tar:
        inside = {f.name.split("/", 1)[1] for f in tar if f.isfile()}
    assert inside == {f"src/{m}" for m in modules} | {"README.md", "LICENSE", "pyproject.toml", "PKG-INFO",
                                                    ".gitignore"}, inside
    subprocess.run(["uv", "run", "--isolated", "--no-project", "--python", sys.executable, "--with", str(wheel),
                    "python", "-c", """
import omnipower as op, pathlib, sys
assert "site-packages" in op.__file__ or "archive" in op.__file__, op.__file__
study = op.plan_comparison(op.Normal(), cohens_d=.5)
assert study.estimate_sample_size(method="formula").n == 64
for study in op.list_references():
    assert getattr(op, study.layer).from_reference(study.name).n_features == study.features
assert op.plan_correlation(op.Normal(), op.Normal(), rho=.5).estimate_power(30, simulations=20).power > .5
"""], cwd=folder, check=True)
print("Both archives hold the package only, and the wheel works.")
