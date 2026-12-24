"""Touchline's per-user OpenAI key in Windows Credential Manager."""

import os
import sys
from getpass import getpass

if sys.platform == "win32":
    import pywintypes
    import win32cred
    import winerror


TARGET = "Touchline.OpenAI"


class KeyStoreError(RuntimeError):
    """Safe to display without the original Windows error or credential."""


def _valid_format(key: str) -> bool:
    return (key.startswith("sk-") and len(key) > 3 and key.isascii()
            and key.isprintable() and " " not in key)


def read_saved_key() -> str:
    if sys.platform != "win32":
        return ""
    try:
        entry = win32cred.CredRead(TARGET, win32cred.CRED_TYPE_GENERIC)
    except pywintypes.error as error:
        if error.winerror == winerror.ERROR_NOT_FOUND:
            return ""
        raise KeyStoreError("Could not access Windows Credential Manager. Check your Windows account.") from None

    blob = entry.get("CredentialBlob")
    if isinstance(blob, bytes):
        try:
            key = blob.decode("utf-16-le")
        except UnicodeDecodeError:
            raise KeyStoreError("The saved key is unreadable. Run Set up OpenAI.cmd again.") from None
        if _valid_format(key):
            return key
    raise KeyStoreError("The saved key has an invalid format. Run Set up OpenAI.cmd again.")


def setup() -> int:
    if sys.platform != "win32":
        print("Windows Credential Manager requires Windows. Use OPENAI_API_KEY on other systems.")
        return 1
    print("Touchline | Set up OpenAI")
    print("Create a secret key at https://platform.openai.com/api-keys in your own browser.")
    print("This saves or replaces Touchline.OpenAI for your Windows account on this PC.")
    print("The key will not appear as you paste it. Leave blank to cancel.")
    try:
        key = getpass("Paste the key here and press Enter: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled. No key was saved.")
        return 1
    if not key:
        print("Cancelled. No key was saved.")
        return 1
    if not _valid_format(key):
        print("Key not saved. Paste the entire secret key starting with sk- and no spaces.")
        return 1
    try:
        win32cred.CredWrite({
            "TargetName": TARGET,
            "UserName": "Touchline",
            "Type": win32cred.CRED_TYPE_GENERIC,
            "Persist": win32cred.CRED_PERSIST_LOCAL_MACHINE,
            "CredentialBlob": key.encode("utf-16-le"),
        })
    except pywintypes.error:
        print("Key not saved. Check Windows Credential Manager access and the key length.")
        return 1
    print("Key saved locally. Open AI brief in Touchline, then select Recheck saved key if needed.")
    if os.getenv("OPENAI_API_KEY", "").strip():
        print("Note: OPENAI_API_KEY overrides this saved key when set.")
    print("No API call was made. Run analyst uses your OpenAI API billing.")
    return 0


if __name__ == "__main__":
    if sys.stdin is not sys.__stdin__ or not sys.stdin or not sys.stdin.isatty():
        sys.exit("Open Set up OpenAI.cmd in a private Windows console. Redirected input is not supported.")
    sys.exit(setup())
