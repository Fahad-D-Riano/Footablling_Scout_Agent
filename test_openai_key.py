import io
import sys
import unittest
from unittest.mock import patch

import openai_key


@unittest.skipUnless(sys.platform == "win32", "Windows Credential Manager")
class KeySetupTests(unittest.TestCase):
    def setUp(self):
        import pywintypes
        import win32cred

        self.cred = win32cred
        self.win_error = pywintypes.error
        self.read = self.enterContext(patch.object(win32cred, "CredRead"))
        self.write = self.enterContext(patch.object(win32cred, "CredWrite"))
        self.prompt = self.enterContext(patch("openai_key.getpass"))
        self.output = self.enterContext(patch("sys.stdout", new_callable=io.StringIO))

    def test_setup_roundtrip_never_prints_the_input(self):
        sample = "sk-" + "example-only-not-a-real-token"
        self.prompt.return_value = "  " + sample + "  "
        self.assertEqual(openai_key.setup(), 0)
        record = self.write.call_args.args[0]
        self.read.return_value = record
        self.assertEqual(openai_key.read_saved_key(), sample)
        self.assertEqual(self.read.call_args.args[:2], (record["TargetName"], record["Type"]))
        self.assertEqual(record["Persist"], self.cred.CRED_PERSIST_LOCAL_MACHINE)
        self.assertNotIn(sample, self.output.getvalue())

    def test_cancel_or_invalid_paste_keeps_the_previous_entry(self):
        for value in ("", "not-a-key", "sk-" + "test value", KeyboardInterrupt()):
            with self.subTest(value=value):
                self.prompt.side_effect = [value]
                self.assertNotEqual(openai_key.setup(), 0)
        self.write.assert_not_called()

    def test_missing_is_distinct_from_denied_or_damaged_storage(self):
        self.read.side_effect = self.win_error(1168, "CredRead", "Not found")
        self.assertEqual(openai_key.read_saved_key(), "")
        self.read.side_effect = self.win_error(5, "CredRead", "private details")
        with self.assertRaises(openai_key.KeyStoreError) as error:
            openai_key.read_saved_key()
        self.assertNotIn("private details", str(error.exception))
        self.read.side_effect = None
        self.read.return_value = {"CredentialBlob": b"\xff"}
        with self.assertRaises(openai_key.KeyStoreError):
            openai_key.read_saved_key()

    def test_write_denied_reports_failure_without_exposing_key(self):
        self.prompt.return_value = "sk-" + "example-only-not-a-real-token"
        self.write.side_effect = self.win_error(5, "CredWrite", "private details")
        self.assertNotEqual(openai_key.setup(), 0)
        self.assertNotIn("private details", self.output.getvalue())
        self.assertIn("not saved", self.output.getvalue().lower())
