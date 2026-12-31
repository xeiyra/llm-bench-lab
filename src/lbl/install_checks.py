"""What the installers ask and check: where llama.cpp and the models are.

``python -m lbl.install_checks llama|models|swap ANSWER`` checks one answer and
prints it as a full path, or says on stderr what is wrong; ``write`` saves
config.toml. install.sh asks the questions itself. install.ps1 leaves them to
``ask`` here, because PowerShell changes quotes and other letters in what it
passes between programs. The same code as the app's decides what counts as a
build and a model.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .config import Config, load_config
from .core import hostos
from .core.capability import detect_layout, discover_builds, first_gpu


def fail(message):
    sys.exit(message)


def folder(text):
    if not text.strip():
        fail("No folder given.")
    path = Path(text.strip()).expanduser().resolve()
    if not path.is_dir():
        fail(f"There is no folder {path}")
    return path


def check_llama(text):
    from .services.builds import build_row

    path = folder(text)
    builds = discover_builds(path)
    if not builds:
        fail(f"No llama-server found in {path}. Give the folder of your built llama.cpp: "
             "your llama.cpp checkout, or the folder holding llama-server.")
    bench = hostos.program_file("llama-bench")
    complete = [b for b in builds if (detect_layout(b)[1] / bench).is_file()]
    if not complete:
        fail(f"llama-server is in {path}, but llama-bench is not. The lab needs both: "
             "build all of llama.cpp.")
    if not any(first_gpu(build_row(b)["devices"]) for b in complete):
        print("Warning: this llama.cpp sees no graphics card. The app will start, but "
              "simple mode cannot measure without one.", file=sys.stderr)
    return str(path)


def check_models(text):
    from .services.models import scan_roots

    whole = text.strip()
    several = "," in whole and not Path(whole).expanduser().is_dir()
    paths = [folder(part) for part in (whole.split(",") if several else [whole])]
    found = scan_roots(paths)
    if not found:
        fail("No .gguf model files found in " + ", ".join(map(str, paths)))
    print(f"Found {len(found)} model(s).", file=sys.stderr)
    return ",".join(map(str, paths))


def check_swap(text):
    from .services.simple import llamaswap_models

    if not text.strip():
        return ""
    path = Path(text.strip()).expanduser().resolve()
    if not path.is_file():
        fail(f"There is no file {path}")
    if llamaswap_models(Config(llamaswap_config=path)) is None:
        fail(f"{path} cannot be read as a llama-swap config with models.")
    return str(path)


def write(llama, models, swap):
    def put(text, start, line):
        return re.sub(f"(?m)^{start} = .*$", lambda _: line, text, count=1)

    def quoted(value):
        return json.dumps(value, ensure_ascii=False)

    text = Path("config.example.toml").read_text(encoding="utf-8")
    text = put(text, "engines_dir", f"engines_dir = {quoted(llama)}")
    several = "," in models and not Path(models).is_dir()
    roots = models.split(",") if several else [models]
    text = put(text, "model_roots", f"model_roots = {quoted(roots)}")
    if swap:
        text = put(text, "# llamaswap_config", f"llamaswap_config = {quoted(swap)}")
    Path("config.toml.new").write_text(text, encoding="utf-8")
    load_config("config.toml.new")
    Path("config.toml.new").replace("config.toml")


def ask(kind, question, default, given):
    """The checked answer to one question; ``given`` on the command line needs
    no question. Ends the installation after three wrong answers."""
    if given:
        return CHECKS[kind](given)
    hint = f" [{default}]: " if default else " (press Enter to skip): "
    for _ in range(3):
        try:
            answer = input(question + hint).strip() or default
        except EOFError:
            fail("\nNo answer: the input ended. Nothing was saved.")
        try:
            return CHECKS[kind](answer)
        except SystemExit as wrong:
            print(wrong, file=sys.stderr)
    fail("Stopping after three tries. Nothing was saved.")


def first_folder(*folders):
    return str(next((f for f in folders if f.is_dir()), folders[0]))


def ask_all(llama="", models="", swap=""):
    home = Path.home()
    asked = not (llama and models)
    llama = ask("llama", "Folder of your llama.cpp build", str(home / "llama.cpp"), llama)
    models = ask("models", "Folder with your model files (.gguf)",
                 first_folder(home / "models", home / ".lmstudio" / "models"), models)
    if swap or asked:
        swap = ask("swap", "Your llama-swap config file, if you use llama-swap", "", swap)
    write(llama, models, swap)
    print("Saved config.toml.")


CHECKS = {"llama": check_llama, "models": check_models, "swap": check_swap}


def main(argv):
    kind, *values = argv
    if kind == "ask":
        options = argparse.ArgumentParser(prog="install.ps1")
        for name in ("--llama", "--models", "--swap"):
            options.add_argument(name, default="")
        ask_all(**vars(options.parse_args(values)))
    elif kind == "write":
        write(*values)
    else:
        print(CHECKS[kind](*values))


if __name__ == "__main__":
    main(sys.argv[1:])
