"""Import shims so lm-polygraph loads under Transformers 5 (Qwen3.6 needs it).

Transformers 5 removed the beam-search scorer module, the *SearchOutput
aliases and validate_stopping_criteria. lm-polygraph imports them only for its
ensemble generation mixins, which ThinkBooster never calls. Placeholders let
the imports succeed; the classes and the function fail loudly if ever used.
"""
import importlib
import sys
import types


def _removed(name):
    def fail(*args, **kwargs):
        raise RuntimeError(f"{name} was removed in Transformers 5")

    return fail


def _install():
    try:
        import transformers  # noqa: F401
    except Exception:
        return
    major = int(transformers.__version__.split(".")[0])
    if major < 5:
        return
    try:
        importlib.import_module("transformers.generation.beam_search")
    except Exception:
        mod = types.ModuleType("transformers.generation.beam_search")
        for name in ("BeamScorer", "BeamSearchScorer", "ConstrainedBeamSearchScorer"):
            setattr(mod, name, type(name, (), {"__init__": _removed(name)}))
        sys.modules["transformers.generation.beam_search"] = mod
    utils = importlib.import_module("transformers.generation.utils")
    output = getattr(utils, "ModelOutput", None)
    for name in ("BeamSearchOutput", "BeamSearchDecoderOnlyOutput",
                 "BeamSearchEncoderDecoderOutput", "GreedySearchOutput",
                 "GreedySearchDecoderOnlyOutput", "GreedySearchEncoderDecoderOutput",
                 "SampleOutput", "SampleDecoderOnlyOutput", "SampleEncoderDecoderOutput"):
        if not hasattr(utils, name) and output is not None:
            setattr(utils, name, output)
    stopping = importlib.import_module("transformers.generation.stopping_criteria")
    if not hasattr(stopping, "validate_stopping_criteria"):
        stopping.validate_stopping_criteria = _removed("validate_stopping_criteria")


_install()

# Renamed in Transformers 5; lm-polygraph imports the old name for its visual
# model adapter only. Transformers replaces its module object in sys.modules on
# first use, so an attribute set here would be lost: add the alias to whichever
# module object a "from transformers import ..." statement receives.
_ALIASES = {"AutoModelForVision2Seq": "AutoModelForImageTextToText"}


def _wrap_import():
    import builtins

    original = builtins.__import__

    def _import(name, globals=None, locals=None, fromlist=(), level=0):
        module = original(name, globals, locals, fromlist, level)
        if level == 0 and name == "transformers" and fromlist:
            for alias, target in _ALIASES.items():
                if alias in fromlist and alias not in module.__dict__:
                    setattr(module, alias, getattr(module, target))
        return module

    builtins.__import__ = _import


_wrap_import()
