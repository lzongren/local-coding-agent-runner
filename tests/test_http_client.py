import unittest
from unittest.mock import patch

from local_coding_agent_runner.http_client import post_sse


class FakeSSEResponse:
    status = 200

    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self.lines)


class HttpClientTests(unittest.TestCase):
    def test_post_sse_requires_at_least_one_data_event(self):
        with patch("urllib.request.urlopen", return_value=FakeSSEResponse([b"data: [DONE]\n"])):
            result = post_sse("http://127.0.0.1/v1/messages", {"stream": True}, timeout=1.0)

        self.assertFalse(result.ok)
        self.assertEqual(result.status, 200)
        self.assertEqual(result.event_count, 0)
        self.assertEqual(result.error, "no SSE data events received")

    def test_post_sse_accepts_data_event(self):
        with patch("urllib.request.urlopen", return_value=FakeSSEResponse([b'data: {"text":"hello"}\n', b"data: [DONE]\n"])):
            result = post_sse("http://127.0.0.1/v1/messages", {"stream": True}, timeout=1.0)

        self.assertTrue(result.ok)
        self.assertEqual(result.event_count, 1)
        self.assertEqual(result.estimated_output_chars, 5)


if __name__ == "__main__":
    unittest.main()
