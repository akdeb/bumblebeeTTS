import errno
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bumblebee import chat, face
from bumblebee.fallback import RadioWorkerError
from bumblebee.face import ASSETS, Handler, GREETINGS, Voice


class FaceTests(unittest.TestCase):
    def setUp(self):
        self.voice = Voice("test", 8765, "static")
        self.voice.speak = Mock(return_value="audio")

    def request(self, path, data=None, origin="http://127.0.0.1:8848"):
        server = SimpleNamespace(server_port=8848, voice=self.voice)
        method = "GET" if data is None else "POST"
        payload = data if isinstance(data, bytes) else json.dumps(data).encode()
        headers = (f"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:8848\r\n"
                   f"Origin: {origin}\r\nX-Bee: 1\r\nContent-Length: {len(payload)}\r\n\r\n")
        client = Mock()
        client.makefile.return_value = io.BytesIO(headers.encode() + payload)
        with patch.object(Handler, "log_message"):
            Handler(client, ("127.0.0.1", 1000), server)
        output = b"".join(args[0] for args, _ in client.sendall.call_args_list)
        head, _, body = output.partition(b"\r\n\r\n")
        return int(head.split()[1]), body

    def test_assets_and_boundaries(self):
        for path in ASSETS:
            status, body = self.request(path)
            self.assertEqual(status, 200)
            self.assertTrue(body)
        self.assertEqual(self.request("/../data/bee.db")[0], 404)
        self.assertEqual(self.request("/turn", {"sample": True}, "https://example.com")[0], 403)
        self.assertEqual(self.request("/turn", {"text": "x"*301})[0], 400)
        self.assertEqual(self.request("/turn", b"x"*17000)[0], 413)
        self.voice.speak.assert_not_called()

    def test_sample_without_llm(self):
        status, body = self.request("/turn", {"sample": True})
        self.assertEqual(status, 200)
        reply = json.loads(body)["reply"]
        self.assertIn(reply, GREETINGS)
        self.voice.speak.assert_called_once_with(reply)

    @patch.object(chat, "_server_up", return_value=True)
    @patch.object(chat, "_ask", return_value="Hi there")
    def test_chat_history(self, ask, server_up):
        status, body = self.request("/turn", {"text":"Hello", "history":[["who", "me"]]*5})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["reply"], "Hi there")
        messages = ask.call_args.args[2]
        self.assertEqual(len(messages), chat.HISTORY+1)
        self.assertEqual(messages[0], {"role":"system","content":chat.SYSTEM})
        self.assertEqual(messages[-1], {"role":"user","content":"Hello"})
        self.voice.speak.assert_called_once_with("Hi there")

    @patch.object(chat, "_server_up", return_value=True)
    @patch.object(chat, "_ask", return_value="Hi there")
    def test_short_history_has_one_system_message(self, ask, server_up):
        for turns in range(3):
            with self.subTest(turns=turns):
                status, _ = self.request("/turn", {"text":"Hello", "history":[["hi", "hello"]]*turns})
                self.assertEqual(status, 200)
                roles = [message["role"] for message in ask.call_args.args[2]]
                self.assertEqual(roles, ["system"] + ["user", "assistant"] * turns + ["user"])

    @patch("bumblebee.face.render")
    def test_radio_worker_failure(self, render):
        voice = Voice("test", 8765, "radio")
        voice.index = Mock()
        render.side_effect = [RadioWorkerError(), [0.1, -0.1]]
        self.assertTrue(voice.speak("Hello"))
        self.assertEqual([c.kwargs["engine"] for c in render.call_args_list], ["radio", "tinyvoca"])
        self.assertEqual(voice.engine, "tinyvoca")

    def test_microphone_turn(self):
        self.voice.transcribe = Mock(return_value="Hi")
        status, body = self.request("/listen", b"recording")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["text"], "Hi")
        self.voice.transcribe.assert_called_once_with(b"recording")

class LauncherTests(unittest.TestCase):
    @patch("bumblebee.face.ThreadingHTTPServer", side_effect=OSError(errno.EADDRINUSE, "busy"))
    @patch("bumblebee.face.HTTPConnection")
    @patch("bumblebee.face.webbrowser.open")
    def test_reopen_only_bumblebee(self, launch, connection, server):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b"Another service"
        with self.assertRaisesRegex(SystemExit, "--http-port"):
            face.serve("test", 8765, "static", 8848, True)
        launch.assert_not_called()
        response.read.return_value = (face.WEB / "index.html").read_bytes()
        face.serve("test", 8765, "static", 8848, True)
        launch.assert_called_once_with("http://127.0.0.1:8848")
