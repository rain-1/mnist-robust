"""Build Lean sources with Lake or a pre-existing offline Mathlib build."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def offline_build(formal, mathlib, requested):
    available = [mathlib / ".lake/build/lib/lean"]
    available.extend(sorted((mathlib / ".lake/packages").glob("*/.lake/build/lib/lean")))
    if not (available[0] / "Mathlib/Basic/Real/Basic.olean").is_file():
        raise SystemExit(f"Mathlib build is missing Lean objects under {available[0]}")
    build = formal / ".lake/offline" / f"{mathlib.name}-{mathlib.stat().st_ino}"
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, [build, *available])))
    built = set()

    def compile_source(source, force=False):
        if source in built:
            return
        relative = source.relative_to(formal).with_suffix(".olean")
        output = build / relative
        dependencies = []
        for module in re.findall(r"^import ([A-Za-z][A-Za-z0-9_.]*)", source.read_text(), re.M):
            local = formal.joinpath(*module.split(".")).with_suffix(".lean")
            if local.is_file():
                compile_source(local)
                dependencies.append(build / local.relative_to(formal).with_suffix(".olean"))
        newest_input = max(p.stat().st_mtime_ns for p in [source, *dependencies])
        if force or not output.exists() or output.stat().st_mtime_ns < newest_input:
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
                pending = Path(temporary) / output.name
                subprocess.run(["lean", "-o", str(pending), str(source)], cwd=formal, env=env, check=True)
                pending.replace(output)
        built.add(source)

    if requested:
        compile_source(formal / requested, force=True)
    else:
        compile_source(formal / "CertifiedMNIST.lean")
        for source in sorted((formal / "Tests").glob("*.lean")):
            compile_source(source)
        for source in sorted((formal / "Generated").glob("Example_*.lean")):
            compile_source(source, force=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, default=Path("formal"))
    parser.add_argument("--file", type=Path, help="Lean source path relative to the formal project")
    args = parser.parse_args()
    formal = args.formal.resolve()
    mathlib = os.environ.get("CERTIFIED_MNIST_MATHLIB_BUILD")
    if mathlib:
        offline_build(formal, Path(mathlib).resolve(), args.file)
    elif args.file:
        source = formal / args.file
        imports = re.findall(r"^import (Generated\.[A-Za-z0-9_]+)", source.read_text(), re.M)
        subprocess.run(["lake", "build", "CertifiedMNIST", *imports], cwd=formal, check=True)
        subprocess.run(["lake", "env", "lean", str(args.file)], cwd=formal, check=True)
    else:
        subprocess.run(["lake", "build"], cwd=formal, check=True)


if __name__ == "__main__":
    main()
