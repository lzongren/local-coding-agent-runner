import unittest

from local_coding_agent_runner.benchmark import build_request
from local_coding_agent_runner.http_client import StreamResult


class BenchmarkTests(unittest.TestCase):
    def test_build_anthropic_request(self):
        url, payload, headers = build_request("http://127.0.0.1:8000", "anthropic_messages", "qwen", "hi", 12)
        self.assertEqual(url, "http://127.0.0.1:8000/v1/messages")
        self.assertEqual(payload["model"], "qwen")
        self.assertTrue(payload["stream"])
        self.assertIn("anthropic-version", headers)

    def test_build_responses_request(self):
        url, payload, headers = build_request("http://127.0.0.1:1234", "openai_responses", "qwen", "hi", 12)
        self.assertEqual(url, "http://127.0.0.1:1234/v1/responses")
        self.assertEqual(payload["max_output_tokens"], 12)
        self.assertIn("Authorization", headers)

    def test_stream_tokens_per_second_prefers_usage(self):
        result = StreamResult(
            ok=True,
            status=200,
            ttft_s=0.1,
            total_s=2.0,
            event_count=3,
            estimated_output_chars=400,
            usage_output_tokens=50,
        )
        self.assertEqual(result.output_tokens_estimate, 50.0)
        self.assertEqual(result.tokens_per_second, 25.0)


if __name__ == "__main__":
    unittest.main()
