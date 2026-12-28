"""Checks before an IFEval run, so a missing piece stops it before any paid call.

IFEval's answers are checked by code, from a separate package. Counting sentences needs NLTK's
"punkt_tab" data, downloaded on first use.
"""

from modeleval.settings import SettingsError

SEED = 0


def prepare() -> None:
    try:
        import langdetect
        from instruction_following_eval import evaluation, instructions_util
    except ImportError as e:
        raise SettingsError(f"IFEval needs an extra package ({e.name}). Run: pip install -r requirements.txt")
    langdetect.DetectorFactory.seed = SEED         # unseeded, the same answer can be graded differently each time
    evaluation.ensure_nltk_resource()
    try:
        instructions_util.count_sentences("One sentence. Two sentences.")
    except LookupError:
        raise SettingsError("IFEval can't count sentences: NLTK's data didn't download. Try: "
                            "python -m nltk.downloader punkt_tab   (on a Mac, a certificate error means you first need "
                            "to run 'Install Certificates.command' in your Python folder under Applications)")
