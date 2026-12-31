"""Every locked release is audited, including versions hidden by platform or Python markers."""

import subprocess
import tempfile
import tomllib
from pathlib import Path


def audit(lock: Path) -> None:
    batches: list[dict[str, str]] = []
    for package in tomllib.loads(lock.read_text())["package"]:
        if package["source"].get("editable") == ".":
            continue
        name = package["name"]
        if "registry" not in package["source"]:
            raise ValueError(f"{name} requires an explicit advisory source")
        version = package["version"].split("+", 1)[0]
        for batch in batches:
            if name not in batch:
                batch[name] = version
                break
        else:
            batches.append({name: version})
    if not batches:
        raise ValueError("empty dependency lock")
    failed = False
    with tempfile.TemporaryDirectory() as directory:
        requirements = Path(directory) / "requirements.txt"
        for batch in batches:
            requirements.write_text("".join(f"{name}=={version}\n" for name, version in sorted(batch.items())))
            result = subprocess.run([
                "uvx", "pip-audit@2.10.0", "-r", str(requirements), "--disable-pip",
                "--no-deps", "--strict", "--progress-spinner", "off",
            ])
            failed |= result.returncode != 0
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    audit(Path("uv.lock"))
