"""End to end against the fake device: stream -> record -> train -> load -> classify -> game.

    python -m unittest discover tests -v

Uses temporary dataset/model folders, so nothing lands in the real ones.
"""
import os
import shutil
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np  # noqa: E402

import config  # noqa: E402
from connection import imu_stream  # noqa: E402
from connection.protocol import UsbDecoder, cobs_decode, cobs_encode, encode_usb_frame, parse_packet  # noqa: E402
from data_collection import collector as col  # noqa: E402
from data_collection import dataset_manager as dm  # noqa: E402
from data_collection import preprocessing as pp  # noqa: E402
from models import evaluate, model_registry, predict, train  # noqa: E402
from tests.fake_device import FakeDevice, bwim_packet, bwio_packet  # noqa: E402


def wait_for(condition, seconds=6.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


class ProtocolTests(unittest.TestCase):
    def test_cobs_round_trip(self):
        for data in (b"", b"\x00\x00", bytes(range(256)) * 3, b"a" * 600):
            encoded = cobs_encode(data)
            self.assertNotIn(0, encoded)
            self.assertEqual(cobs_decode(encoded), data)

    def test_existing_firmware_frame_offsets(self):
        # Built from the firmware's packed struct, field by field.
        import struct
        frame = struct.pack("<IQIQ8H3fBBH", 1, 2000, 7, 1234567, *[4095] * 8, 1.5, -2.5, 30.0, 1, 0, 0)
        header = struct.pack("<4sBBHIIIIHH", b"BWIM", 2, 1, 56, 9, 0, 0, 0, 0, 0)
        packet = parse_packet(header + frame)
        self.assertEqual((packet.sequence, packet.imu_id[0], packet.imu_ts_us[0]), (9, 7, 1234567))
        np.testing.assert_allclose(packet.values[0, :3], [1.5, -2.5, 30.0])
        self.assertTrue(np.isnan(packet.values[0, 3:]).all())
        self.assertNotIn(4095, packet.values)

    def test_usb_decoder_rejects_corruption(self):
        good = encode_usb_frame(bwim_packet(1, [(1, 10, (1, 2, 3))]))
        broken = bytearray(good)
        broken[20] ^= 0x55
        decoder = UsbDecoder()
        out = decoder.feed(b"boot text\x00" + bytes(broken) + good[:30])
        out += decoder.feed(good[30:])
        self.assertEqual(len(out), 1)
        self.assertEqual(decoder.bad, 1)

    def test_imu_only_packet(self):
        packet = parse_packet(bwio_packet(3, [(1, 5, (1, 2, 3), (4, 5, 6), (7, 8, 9))]))
        np.testing.assert_allclose(packet.values[0], range(1, 10))


class PreprocessingTests(unittest.TestCase):
    def test_offsets_do_not_depend_on_heading_or_wrap(self):
        t = np.linspace(0, 1, 50)
        for base in (0.0, 179.0, -90.0):
            rpy = np.zeros((50, 3))
            rpy[:, 2] = (base + np.linspace(0, 20, 50) + 180) % 360 - 180
            neutral = pp.mean_quat(rpy[:1])
            out = pp.derive(t, rpy, neutral)
            np.testing.assert_allclose(out[-1, :3], [0, 0, 20], atol=1e-6)
            np.testing.assert_allclose(out[5:, 5], 20.0 * 49 / 50 * 50 / 49, atol=0.5)

    def test_splits_keep_trials_and_recordings_apart(self):
        # 3 recordings x (4 gestures x 2 repetitions), each trial 10 windows: 5 gesture + 5 REST
        trials = np.repeat(np.arange(24), 10)
        files = np.repeat(np.arange(3), 80)
        y = np.concatenate([[g] * 5 + [config.REST] * 5 for g in config.GESTURES * 6])
        (train_idx, test_idx), = evaluate.trial_split(y, trials, 0.2)
        self.assertFalse(set(trials[train_idx]) & set(trials[test_idx]))
        self.assertEqual(set(y[test_idx]), set(y))
        folds = evaluate.recording_folds(y, files)
        self.assertEqual(len(folds), 3)
        for tr, te in folds:
            self.assertFalse(set(files[tr]) & set(files[te]))
        self.assertIsNone(evaluate.recording_folds(y[:80], files[:80]))
        with self.assertRaises(ValueError):
            evaluate.trial_split(y[:40], trials[:40])          # one repetition only

    def test_protocol_order(self):
        steps = col.build_steps(["UP", "DOWN"], 2, 4, 3, 1, 3)
        self.assertEqual([s["label"] for s in steps if s["phase"] == "active"], ["UP", "DOWN", "UP", "DOWN"])
        self.assertEqual(steps[-1]["start"] + steps[-1]["seconds"], 44)


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        config.DATASETS_DIR = os.path.join(cls.tmp, "datasets")
        config.MODELS_DIR = os.path.join(cls.tmp, "models")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_end_to_end(self):
        device = FakeDevice()
        stream = imu_stream.IMUStream()
        self.addCleanup(device.close)
        self.addCleanup(stream.disconnect)
        stream.connect(device.url)
        self.assertTrue(wait_for(lambda: stream.streaming), stream.error)
        time.sleep(1.5)
        self.assertEqual(stream.fields, config.ORIENTATION_FIELDS)
        self.assertGreater(stream.rates()[0], 150)
        self.assertEqual(stream.lost_packets, 0)

        recorder = col.Collector(stream)

        def run_session(on_status=None):
            recorder.start("t", config.GESTURES, reps=2, prepare_s=0.8, perform_s=1.2, return_s=0.5,
                           rest_s=0.6, countdown=0.3)

            def drive():
                status = recorder.tick()
                step = status["step"]
                active = status["state"] == col.RECORDING and step and step["phase"] == "active"
                device.pose = step["label"] if active else "REST"
                if on_status:
                    on_status(status)
                return status["state"] == col.IDLE
            self.assertTrue(wait_for(drive, 60), recorder.message)
            self.assertTrue(recorder.last_saved, recorder.message)

        paused = []

        def pause_once(status):
            step = status["step"]
            if not paused and status["state"] == col.RECORDING and step["cycle"] == 3 and step["phase"] == "active":
                recorder.pause()
                time.sleep(0.4)
                recorder.resume()
                paused.append(True)

        run_session(pause_once)
        # ONE session: one file, every gesture labelled in it, and it is enough to train on
        recordings = dm.list_recordings("t")
        self.assertEqual(len(recordings), 1)
        self.assertEqual(recordings[0]["labels"], config.GESTURES)
        self.assertTrue(recordings[0]["simulated"])
        frame = dm.load_recording(recordings[0]["path"])[0]
        self.assertEqual(list(frame.columns),
                         ["timestamp", "roll", "pitch", "yaw", "rep", "phase", "label", "cycle"])
        self.assertIn("aborted", set(frame["phase"]))          # the paused trial was redone
        self.assertEqual(set(frame["label"]), set(config.LABELS))
        self.assertEqual(frame["cycle"].max(), 8)
        single = train.train("t", ["Random Forest"])
        self.assertEqual(single[0][1]["split"], "trials")

        # a second session allows whole recordings to be held out; every model trains
        run_session()
        results = train.train("t", list(model_registry.MODELS), split="recordings")
        self.assertEqual(len(results), len(model_registry.MODELS))
        for path, art in results:
            self.assertEqual(art["split"], "recordings")
            print(f"  [simulated] {art['model_name']:22s} acc {art['metrics']['accuracy']:.3f}")
        self.assertEqual(len(model_registry.list_models()), len(results) + 1)
        best_path = max(results, key=lambda r: r[1]["metrics"]["f1"])[0]

        # losing the link pauses the session; ending it keeps the complete trials
        recorder.start("u", ["UP", "DOWN"], reps=2, prepare_s=0.5, perform_s=1.0, return_s=0.5, rest_s=0.5,
                       countdown=0.1)
        self.assertTrue(wait_for(lambda: recorder.tick()["step"]["cycle"] == 2, 20))
        generation = stream.generation
        device.drop_link()
        self.assertTrue(wait_for(lambda: recorder.tick()["state"] == col.PAUSED, 8))
        self.assertTrue(wait_for(lambda: stream.streaming and stream.generation > generation, 10), stream.error)
        self.assertTrue(recorder.stop())
        kept = dm.list_recordings("u")
        self.assertEqual((len(kept), kept[0]["trials"], kept[0]["interrupted"]), (1, 1, True))

        artifact = model_registry.load(best_path)

        live = predict.LiveClassifier(stream)
        live.load(artifact)
        device.pose = "REST"
        time.sleep(1.5)
        live.start()
        self.addCleanup(live.stop)
        for pose in ("UP", "REST", "LEFT", "REST", "DOWN", "REST", "RIGHT", "REST"):
            device.pose = pose
            self.assertTrue(wait_for(lambda: live.result["valid"] and live.result["gesture"] == pose, 4),
                            f"wanted {pose}, got {live.result}")

        # the game moves on classifier output and halts when the link drops
        from game import game_controller, imu_game
        imu_game.pygame.init()
        screen = imu_game.pygame.display.set_mode((imu_game.W, imu_game.H))
        game = imu_game.Game()
        device.pose = "RIGHT"
        self.assertTrue(wait_for(lambda: live.result["gesture"] == "RIGHT"))
        x0 = game.pos.x
        for _ in range(30):
            game.set_state(game_controller.make_state(stream, live))
            game.update(1 / 60)
            time.sleep(1 / 60)
        self.assertGreater(game.pos.x, x0 + 60)
        game.draw(screen, 60)
        shot = os.environ.get("BIOWAVE_SCREENSHOT_DIR")
        if shot:
            imu_game.pygame.image.save(screen, os.path.join(shot, "game.png"))

        generation = stream.generation
        device.drop_link()
        self.assertTrue(wait_for(lambda: not stream.streaming, 6))
        time.sleep(0.2)
        game.set_state(game_controller.make_state(stream, live))
        self.assertIsNone(game.direction())
        self.assertTrue(wait_for(lambda: stream.streaming and stream.generation > generation, 10), stream.error)
        imu_game.pygame.quit()


if __name__ == "__main__":
    unittest.main()
