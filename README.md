# BioWave IMU

Standalone motion tracking and gesture control from the armband's IMU (BNO080 on the ESP32-S3):

**ESP32-S3 → IMU stream → dataset → preprocessing → training → live classification → game**

It does not import or launch the original BioWave application.

## Run

Double-click `run_biowave_imu.bat`, or:

```powershell
.\.venv\Scripts\python.exe main.py
```

On another computer: `python -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

## What the hardware sends

| | Existing firmware (`emg-imu-2.0.0`) | Optional IMU-only sketch |
|---|---|---|
| Roll, pitch, yaw | yes | yes |
| Accelerometer X/Y/Z | **no** | yes |
| Gyroscope X/Y/Z | **no** | yes |
| Packet | `BWIM` v2 | `BWIO` v1 |

The existing firmware only enables the BNO080 rotation vector, so raw acceleration and angular velocity never leave
the board. With it, the app works from orientation and derives an angular rate, which the graphs label as derived.

Its packets also carry the eight analog channels. The app's frame layout addresses only the IMU byte offsets, so
those bytes are never decoded, stored or used (they are still covered by the packet checksum). The IMU-only sketch
removes them at the source.

### IMU-only sketch (optional)

`firmware/IMU_ONLY_STREAMER/` was derived from the V2 sketch; the original is unchanged. It has been compiled
against ESP32 core 3.3.12 with a stand-in for the sensor library, **not** with the real library and **not** on
hardware.

1. In the Arduino IDE install *SparkFun BNO08x*.
2. Copy your `secrets.h` next to the sketch (or copy `secrets.example.h` and set a key).
3. Flash it. Flashing the previous sketch again restores the EMG application's firmware.

## Connecting

Dashboard → **Hardware link**. Close the other BioWave app first: the board streams to one program at a time.

* **Wireless (Wi-Fi):** the board is searched for automatically. Pick it (or type its IP address), enter the
  **device access key** (`DEVICE_ACCESS_KEY_VALUE` from the `secrets.h` the board was flashed with) and press
  CONNECT WIRELESS. The key is checked before connecting. It stays in memory unless you tick *Remember*, which
  writes it unencrypted to `device_secret.json` in this folder.
* **First-time Wi-Fi setup:** SET UP WI-FI OVER USB sends your network name and password to the board.
* **Wired (USB):** pick the COM port (or AUTO-DETECT). No key is needed.

The PC and the board must be on the same network. The board supports 2.4 GHz Wi-Fi only.

## Recording

Wear the band the same way every time, with the sensor's x axis along the forearm if possible.

One **session** records every gesture, repeated, into **one file** with a label on every row (the BioWave task
protocol). Enter a dataset name, check the gesture list and press **START SESSION**. Each trial is:

| Phase | Default | What you do | Used in training as |
|---|---|---|---|
| Prepare | 4 s | hold your neutral pose | REST, and the trial's reference pose |
| Perform | 3 s | move and hold | the gesture |
| Return | 1 s | go back to neutral | not used (it looks like the opposite gesture) |
| Rest | 3 s | stay relaxed | REST |

With 4 gestures and 9 repetitions that is 36 trials, about 7 minutes. Repetitions and timings are editable.

* **PAUSE / RESUME** restarts the interrupted trial from Prepare. Losing the sensor link pauses by itself.
* **END SESSION** keeps the complete trials as a partial recording, or discards them. The file is also saved every
  5 trials, so a crash does not lose the session.
* Participant ID, hand and session day are optional and go into the metadata.
* You can add gestures of your own to the list. They are trained and shown live, but only UP, DOWN, LEFT and RIGHT
  move the ship.

Files: `datasets/<name>/sessions/session_<who>_<date>_<time>.csv` with columns
`timestamp, roll, pitch, yaw[, acc_*, gyro_*], rep, phase, label, cycle`, plus a `.json` with the protocol, source
and firmware. Older one-gesture files (`datasets/<name>/<GESTURE>/`) still open and train.
Deleted recordings go to `datasets/_trash/`.

## Training

Three tabs, as in the BioWave training window:

1. **Data**: pick a dataset and tick recordings (ADD FILES brings in others).
2. **Models**: Random Forest, Extra Trees, SVM (RBF and linear), KNN, Decision Tree, Logistic Regression, LDA,
   Gradient Boosting and a small neural network, each with its settings, plus window, trim, test data and seed.
3. **Results**: accuracy, balanced accuracy, F1, train and predict time, confusion matrix, per class scores.

**Test data** is either held-out repetitions (works with one session; optimistic, because repetitions of one sitting
are alike) or held-out whole recordings (needs every gesture in 2 or more recordings). The saved model is refitted on
all the ticked data and lands in `trained_models/<model>/<run>_<time>/` with its report.

Orientation is turned into offsets from the neutral pose (compass heading removed) and angular rates, resampled to
100 Hz and cut into 0.5 s windows. A model trained on one person or one placement may do much worse on another.

## Live control and game

Hold neutral and press START (or RECENTER at any time). Tilting away from neutral gives a direction; coming back
stops. **Sensitivity** sets how far you must tilt (dead zone 4° to 20°).

Game keys: `C` recenter, `+/-` speed, `[ ]` sensitivity, `T` trail, `ESC` quit. Arrow keys work only if debug mode is
ticked before launch and switched on with `F1`; the game then shows a banner.

## Testing without hardware

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

```powershell
.\.venv\Scripts\python.exe tests\fake_device.py
```

With the second running, connect to `socket://127.0.0.1:7000`. Anything from that source is marked **SIMULATED** in
the app, the recordings and the models.

## Not included

The 1D CNN of the BioWave app (PyTorch is not installed here), and its study-only forms (consent, room
conditions, electrode placement).

## Hardware checklist (not yet run on a real board)

- [ ] Dashboard shows STREAMING and a sample rate near the IMU rate
- [ ] Tilting up/down and left/right moves clearly different traces
- [ ] Pulling the USB cable shows RECONNECTING, and it recovers when plugged back
- [ ] Record, train, START, and check each direction on the compass
- [ ] Game follows the gestures
