import hashlib
import json
import unittest
from unittest.mock import patch

from jobs.translation import translate_text


class TranslationSettingsTests(unittest.TestCase):
    def test_dotenv_controls_client_and_model(self):
        variables = {
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": "https://example.test/api",
            "LLM_MODEL": "test-model",
        }
        with patch.dict("os.environ", variables, clear=True), \
             patch.object(translate_text, "load_dotenv") as load, \
             patch.object(translate_text, "OpenAI") as client_class:
            client = translate_text.create_client()
            load.assert_called_once_with(translate_text.ROOT / ".env", override=False)
            client_class.assert_called_once_with(
                api_key="test-key", base_url="https://example.test/api", timeout=120.0
            )
            client.chat.completions.create.return_value.choices = []
            with self.assertRaisesRegex(ValueError, "no text response"):
                translate_text.request_qwen(client, "test")
            self.assertEqual(
                client.chat.completions.create.call_args.kwargs["model"], "test-model"
            )

    def test_cache_key_preserves_default_and_changes_with_model(self):
        expected = hashlib.sha256(json.dumps({
            "version": translate_text.POLICY_VERSION,
            "model": "qwen-3.8-27b",
            "endpoint": "https://api.siemens.com/llm/v1",
        }, sort_keys=True).encode("utf-8")).hexdigest()
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(translate_text.policy_key(), expected)
        with patch.dict("os.environ", {"LLM_MODEL": "other-model"}, clear=True):
            self.assertNotEqual(translate_text.policy_key(), expected)

    def test_insecure_endpoint_is_rejected(self):
        with patch.dict("os.environ", {"OPENAI_BASE_URL": "http://example.test"}, clear=True):
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                translate_text.translation_settings()


if __name__ == "__main__":
    unittest.main()
