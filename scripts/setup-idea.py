#!/usr/bin/env python3
"""Configure IntelliJ IDEA for this project. Run it with IntelliJ CLOSED.

    make idea

IntelliJ opens a folder containing a pyproject.toml as a *Java* module by default, which is why
every Python token — including `from __future__ import annotations` — comes up underlined: there
is no Python SDK attached, so the inspector is resolving against nothing.

This script does the three things that fixes, and it does them idempotently:

  1. Registers a Python SDK pointing at this project's `.venv`, MERGED into the IDE's global
     `jdk.table.xml` (backed up first — that file is shared with every other project you have
     open, and clobbering it would break their interpreters).
  2. Rewrites `.idea/<module>.iml` as a PYTHON_MODULE with `src/` marked as a source root. That
     second part is the one people miss: this is a src-layout project, so `import dss` stays red
     even with the right SDK selected unless IntelliJ is told where the package actually lives.
  3. Points the project SDK at the new interpreter and clears the stale Java one.

Why a script rather than committed `.idea` files: the SDK has to be registered in IntelliJ's
*global* config, which is per-machine and outside the repo. A committed `.iml` alone would
reference an SDK name that does not exist on the reviewer's machine and would resolve to nothing.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import sysconfig
import uuid
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
VENV = PROJECT / ".venv"
HOME = Path.home()

SDK_NAME = f"Python 3.12 ({PROJECT.name})"


def die(msg: str) -> None:
    print(f"\033[31m  {msg}\033[0m")
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"\033[32m  ✓\033[0m {msg}")


def macro(p: Path | str) -> str:
    """IntelliJ stores home-relative paths with a $USER_HOME$ macro."""
    s = str(p)
    return s.replace(str(HOME), "$USER_HOME$", 1) if s.startswith(str(HOME)) else s


def idea_config_dir() -> Path:
    base = HOME / "Library/Application Support/JetBrains"
    dirs = sorted(base.glob("IntelliJIdea*"))
    if not dirs:
        die(f"no IntelliJ config found under {base}")
    return dirs[-1]  # newest


def assert_not_running() -> None:
    r = subprocess.run(
        ["pgrep", "-f", "IntelliJ IDEA.app"], capture_output=True, text=True, check=False
    )
    if r.stdout.strip():
        die(
            "IntelliJ is RUNNING. Quit it (Cmd+Q) and re-run — it holds the project model in\n"
            "  memory and overwrites .idea on exit, so anything written now would be lost."
        )


# ---------------------------------------------------------------- SDK


def sdk_block(stdlib: Path, site_packages: Path, version: str) -> str:
    plug = "$APPLICATION_PLUGINS_DIR$/python-ce/helpers/typeshed"
    roots = [
        macro(stdlib),
        macro(stdlib / "lib-dynload"),
        macro(site_packages),  # <- the venv's packages: fastapi, redis, opensearchpy, …
    ]
    root_xml = "\n".join(f'            <root url="file://{r}" type="simple" />' for r in roots)
    return f"""    <jdk version="2">
      <name value="{SDK_NAME}" />
      <type value="Python SDK" />
      <version value="{version}" />
      <homePath value="{macro(VENV / "bin" / "python")}" />
      <roots>
        <annotationsPath>
          <root type="composite" />
        </annotationsPath>
        <classPath>
          <root type="composite">
{root_xml}
            <root url="file://{plug}/stdlib" type="simple" />
          </root>
        </classPath>
        <javadocPath>
          <root type="composite" />
        </javadocPath>
        <sourcePath>
          <root type="composite" />
        </sourcePath>
      </roots>
      <additional SDK_UUID="{uuid.uuid4()}">
        <setting name="FLAVOR_ID" value="VirtualEnvSdkFlavor" />
        <setting name="FLAVOR_DATA" value="{{}}" />
      </additional>
    </jdk>"""


def register_sdk(cfg: Path) -> None:
    table = cfg / "options" / "jdk.table.xml"
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    site = Path(
        subprocess.run(
            [
                str(VENV / "bin" / "python"),
                "-c",
                "import sysconfig;print(sysconfig.get_paths()['purelib'])",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    stdlib = Path(
        subprocess.run(
            [
                str(VENV / "bin" / "python"),
                "-c",
                "import sysconfig;print(sysconfig.get_paths()['stdlib'])",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    version = subprocess.run(
        [
            str(VENV / "bin" / "python"),
            "-c",
            "import sys;print('Python %d.%d.%d' % sys.version_info[:3])",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    if not table.exists():
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text(
            '<application>\n  <component name="ProjectJdkTable">\n  </component>\n</application>\n'
        )

    xml = table.read_text()

    # This file is shared with every other project. Back it up before touching it.
    backup = table.with_suffix(".xml.bak")
    shutil.copy2(table, backup)

    block = sdk_block(stdlib, site, version)

    # Idempotent: replace our own entry if it is already there, never duplicate it.
    existing = re.search(
        rf'  <jdk version="2">\s*<name value="{re.escape(SDK_NAME)}" />.*?</jdk>', xml, re.S
    )
    if existing:
        xml = xml[: existing.start()] + block.lstrip("\n") + xml[existing.end() :]
        ok(f"updated existing SDK '{SDK_NAME}'")
    else:
        xml = xml.replace(
            '<component name="ProjectJdkTable">',
            f'<component name="ProjectJdkTable">\n{block}',
            1,
        )
        ok(f"registered SDK '{SDK_NAME}' -> {VENV}/bin/python")

    table.write_text(xml)
    print(f"    (backup: {backup})")


# ---------------------------------------------------------------- project files


IML = """<?xml version="1.0" encoding="UTF-8"?>
<module type="PYTHON_MODULE" version="4">
  <component name="NewModuleRootManager">
    <content url="file://$MODULE_DIR$">
      <!-- src-layout: the package lives at src/dss, so `src` is the source root.
           Without this, `import dss` stays unresolved even with the SDK set. -->
      <sourceFolder url="file://$MODULE_DIR$/src" isTestSource="false" />
      <sourceFolder url="file://$MODULE_DIR$/tests" isTestSource="true" />
      <excludeFolder url="file://$MODULE_DIR$/.venv" />
      <excludeFolder url="file://$MODULE_DIR$/.ruff_cache" />
      <excludeFolder url="file://$MODULE_DIR$/.mypy_cache" />
      <excludeFolder url="file://$MODULE_DIR$/.pytest_cache" />
      <excludeFolder url="file://$MODULE_DIR$/.hypothesis" />
    </content>
    <orderEntry type="jdk" jdkName="{sdk}" jdkType="Python SDK" />
    <orderEntry type="sourceFolder" forTests="false" />
  </component>
</module>
"""

MISC = """<?xml version="1.0" encoding="UTF-8"?>
<project version="4">
  <component name="ProjectRootManager" version="2" project-jdk-name="{sdk}" project-jdk-type="Python SDK" />
</project>
"""

MODULES = """<?xml version="1.0" encoding="UTF-8"?>
<project version="4">
  <component name="ProjectModuleManager">
    <modules>
      <module fileurl="file://$PROJECT_DIR$/.idea/{name}.iml" filepath="$PROJECT_DIR$/.idea/{name}.iml" />
    </modules>
  </component>
</project>
"""


def write_project_files() -> None:
    idea = PROJECT / ".idea"
    idea.mkdir(exist_ok=True)
    name = PROJECT.name

    (idea / f"{name}.iml").write_text(IML.format(sdk=SDK_NAME))
    ok(f".idea/{name}.iml -> PYTHON_MODULE (src=Sources, tests=Tests, .venv excluded)")

    (idea / "misc.xml").write_text(MISC.format(sdk=SDK_NAME))
    ok(".idea/misc.xml  -> project SDK is Python (was a Java JDK)")

    (idea / "modules.xml").write_text(MODULES.format(name=name))

    # A leftover from IntelliJ guessing this was a Go project. Harmless, but it is part of why
    # it never offered to configure Python.
    stray = idea / "go.imports.xml"
    if stray.exists():
        stray.unlink()
        ok("removed .idea/go.imports.xml (leftover from the Go/Java misdetection)")


def gitignore_idea() -> None:
    gi = PROJECT / ".gitignore"
    text = gi.read_text() if gi.exists() else ""
    if ".idea/" not in text:
        gi.write_text(
            text.rstrip("\n") + "\n\n# IDE — machine-specific; run `make idea` instead.\n.idea/\n"
        )
        ok("added .idea/ to .gitignore")


def main() -> int:
    print()
    assert_not_running()

    if not (VENV / "bin" / "python").exists():
        die("no .venv — run `make setup` first")

    cfg = idea_config_dir()
    print(f"  IntelliJ config: {cfg.name}\n")

    register_sdk(cfg)
    write_project_files()
    gitignore_idea()

    print(
        "\n  Done. Reopen the project in IntelliJ.\n"
        "  If anything still looks red: File -> Invalidate Caches -> Invalidate and Restart.\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
