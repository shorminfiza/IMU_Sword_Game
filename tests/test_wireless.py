"""Wi-Fi control protocol against a pretend board that verifies signatures like the firmware."""
import hashlib
import hmac
import os
import socket
import sys
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from connection import imu_connection as link  # noqa: E402
from connection import imu_stream  # noqa: E402
from tests.fake_device import bwim_packet  # noqa: E402

KEY = "test-key-0123456789abcdef"


class FakeWifiBoard:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.01)
        self.port = self.sock.getsockname()[1]
        self.challenges, self.target, self.pings = {}, None, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.sock.close()

    def _run(self):
        sequence = sample = 0
        while not self._stop.is_set():
            try:
                data, addr = self.sock.recvfrom(384)
                self._handle(data.decode(), addr)
            except OSError:
                pass
            if self.target:
                sample += 1
                packet = bwim_packet(sequence, [(sample, sample * 10000, (0.0, 0.0, 0.0))])
                self.sock.sendto(packet, self.target)
                sequence += 1

    def _handle(self, message, addr):
        def reply(text):
            self.sock.sendto(text.encode(), addr)
        parts = message.split("|")
        if message == "CHALLENGE":
            self.challenges[addr] = os.urandom(8).hex()
            return reply("CHALLENGE|" + self.challenges[addr])
        signed = "|".join(parts[:-1])
        expected = hmac.new(KEY.encode(), signed.encode(), hashlib.sha256).hexdigest()
        if self.challenges.pop(addr, None) != parts[1] or parts[-1] != expected:
            return reply("ERR|AUTH_FAILED")
        if parts[0] == "START":
            self.target = (parts[2], int(parts[3]))
            return reply("ACK|STARTED")
        if parts[0] == "STOP":
            self.target = None
            return reply("ACK|STOPPED")
        self.pings += 1
        return reply("ACK|PONG")


def wait_for(condition, seconds=6.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


class WirelessTests(unittest.TestCase):
    def setUp(self):
        self.board = FakeWifiBoard()
        self.saved = config.WIFI_CONTROL_PORT, link.WifiTransport.KEEPALIVE_S
        config.WIFI_CONTROL_PORT, link.WifiTransport.KEEPALIVE_S = self.board.port, 0.4
        self.stream = imu_stream.IMUStream()

    def tearDown(self):
        self.stream.disconnect()
        self.board.close()
        config.WIFI_CONTROL_PORT, link.WifiTransport.KEEPALIVE_S = self.saved

    def test_wrong_key_is_refused_without_retrying(self):
        with self.assertRaises(link.AuthError):
            link.command("127.0.0.1", "w" * 20, "PING")
        self.stream.connect("wifi://127.0.0.1", "w" * 20)
        self.assertTrue(wait_for(lambda: not self.stream.running))
        self.assertEqual(self.stream.state, imu_stream.DISCONNECTED)
        self.assertIn("key", self.stream.error)

    def test_stream_keepalive_and_stop(self):
        self.stream.connect("wifi://127.0.0.1", KEY)
        self.assertTrue(wait_for(lambda: self.stream.streaming), self.stream.error)
        self.assertTrue(wait_for(lambda: self.board.pings >= 2))
        self.assertTrue(self.stream.streaming)
        self.assertEqual((self.stream.bad_frames, self.stream.lost_packets), (0, 0))
        self.stream.disconnect()
        self.assertTrue(wait_for(lambda: self.board.target is None, 2))


if __name__ == "__main__":
    unittest.main()
