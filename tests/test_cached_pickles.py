"""Every cached model must name its class by an importable module, never `__main__` (audit 2026-11-11,
H1: the first item 10 MLPs were pickled from the training script as `__main__.MLPDecoder` and loaded
nowhere else).

torch.save writes a zip archive whose `data.pkl` holds the pickled object. This test reads the class
references (GLOBAL and STACK_GLOBAL opcodes) of every `models/**/*.pt` without loading anything.
"""
import pickletools
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "models"
STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING",
              "SHORT_BINSTRING"}


def class_references(pickle_bytes):
    """Set of (module, name) pairs that a pickle imports."""
    out = set()
    strings = []
    for opcode, arg, _ in pickletools.genops(pickle_bytes):
        if opcode.name in STRING_OPS:
            strings.append(arg)
        elif opcode.name == "GLOBAL":
            module, name = arg.split(" ", 1)
            out.add((module, name))
        elif opcode.name == "STACK_GLOBAL":
            out.add((strings[-2], strings[-1]))
    return out


def pickle_of(path):
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if member.endswith("/data.pkl") or member == "data.pkl":
                return archive.read(member)
    raise AssertionError(f"no data.pkl in {path}")


def test_class_reference_reader_on_a_known_pickle():
    import pickle

    class Local:                       # defined in this test module, not __main__
        pass
    Local.__module__ = "__main__"
    Local.__qualname__ = "Local"
    import sys
    sys.modules["__main__"].Local = Local
    try:
        references = class_references(pickle.dumps(Local(), protocol=4))
    finally:
        del sys.modules["__main__"].Local
    assert ("__main__", "Local") in references


def test_no_cached_model_names_a_main_class():
    offenders = []
    n = 0
    for path in sorted(MODELS.glob("*/*.pt")):
        n += 1
        for module, name in class_references(pickle_of(path)):
            if module == "__main__":
                offenders.append(f"{path.relative_to(REPO)}: __main__.{name}")
    assert n > 0
    assert offenders == [], f"{len(offenders)} cached models name __main__ classes: {offenders[:5]}"
