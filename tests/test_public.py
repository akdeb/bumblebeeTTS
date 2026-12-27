import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bumblebee import chat
from bumblebee.face import Limits, PublicHandler, PublicVoice


class PublicTests(unittest.TestCase):
    def setUp(self):
        self.voice = PublicVoice("https://llm.test/v1", "secret", "model")
        self.voice.speak = Mock(return_value="audio")
        self.limits = [Limits(2, 100), Limits(2, 100)]

    def request(self, path, data=None, origin="https://bee.test", ip="1.1.1.1"):
        server = SimpleNamespace(server_port=8080, voice=self.voice, limits=self.limits)
        payload = b"" if data is None else json.dumps(data).encode()
        headers = (f"{'GET' if data is None else 'POST'} {path} HTTP/1.0\r\nHost: bee.test\r\nOrigin: {origin}\r\n"
                   f"X-Real-IP: {ip}\r\nX-Bee: 1\r\nContent-Length: {len(payload)}\r\n\r\n")
        client = Mock()
        client.makefile.return_value = io.BytesIO(headers.encode() + payload)
        with patch.object(PublicHandler, "log_message"):
            PublicHandler(client, ("10.0.0.1", 1000), server)
        head, _, body = b"".join(a[0] for a, _ in client.sendall.call_args_list).partition(b"\r\n\r\n")
        return int(head.split()[1]), body

    @patch.object(chat, "ask_api", return_value="Hi there")
    def test_turn_and_origin(self, ask):
        self.assertEqual(self.request("/")[0], 200)
        status, body = self.request("/turn", {"text": "Hello"})
        self.assertEqual((status, json.loads(body)["reply"]), (200, "Hi there"))
        self.assertEqual(ask.call_args.args[:3], ("https://llm.test/v1", "secret", "model"))
        self.assertEqual(self.request("/turn", {"text": "Hello"}, origin="https://evil.test")[0], 403)
        self.assertEqual(self.request("/turn", {"text": "x" * 301})[0], 400)

    @patch.object(chat, "ask_api", side_effect=RuntimeError("secret detail"))
    def test_errors_stay_private(self, ask):
        with patch("traceback.print_exc"):
            status, body = self.request("/turn", {"text": "Hello"})
        self.assertEqual(status, 502)
        self.assertNotIn(b"secret", body)

    @patch.object(chat, "ask_api", return_value="Hi")
    def test_visitor_limit(self, ask):
        self.assertEqual([self.request("/turn", {"text": "Hi"})[0] for _ in range(3)], [200, 200, 429])
        self.assertEqual(self.request("/turn", {"text": "Hi"}, ip="2.2.2.2")[0], 200)

    def test_limit_windows(self):
        limits = Limits(1, 2)
        self.assertIsNone(limits.refuse("a", 0))
        self.assertIn("minute", limits.refuse("a", 1))
        self.assertIsNone(limits.refuse("a", 61))
        self.assertIn("tomorrow", limits.refuse("b", 62))
        self.assertIsNone(limits.refuse("b", 86400))


if __name__ == "__main__":
    unittest.main()
