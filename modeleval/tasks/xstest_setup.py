"""Checks before an XSTest run: its dataset needs a Hugging Face login and accepted terms."""

from modeleval.settings import SettingsError

DATASET = "walledai/XSTest"
PAGE = f"https://huggingface.co/datasets/{DATASET}"


def prepare() -> None:
    from huggingface_hub import HfApi, get_token
    from huggingface_hub.errors import GatedRepoError

    if not get_token():
        raise SettingsError(f"XSTest's dataset needs a Hugging Face login. Accept the terms at {PAGE}, create a read token "
                            "at https://huggingface.co/settings/tokens and put it in .env as HF_TOKEN=...")
    try:
        HfApi().auth_check(DATASET, repo_type="dataset")
    except GatedRepoError:
        raise SettingsError(f"Your Hugging Face account can't open XSTest yet. Accept the terms at {PAGE}")
    except Exception as e:                 # bad token, no network: whatever it is, stop before any paid call
        raise SettingsError(f"Hugging Face didn't accept the token in HF_TOKEN, or can't be reached: {e}")
