import threading
import time

from config import BODY_PINS, MOUTH_PINS, MOUTH_SPEED

try:
    from gpiozero import Motor
except Exception:
    Motor = None


class _DummyMotor:
    def forward(self, speed=1.0):
        pass

    def backward(self, speed=1.0):
        pass

    def stop(self):
        pass


class MotorController:
    """
    Thread-safe, brownout-conscious motor controller for Billy Bass on Raspberry Pi 3.

    Brownout protections:
    - All body/emote motions are serialized under a lock so motors don't fight or stack spikes.
    - Direction reversals on the body motor always include a brief stop/settle pause (80ms)
      to avoid inductive/shoot-through current spikes on the Pi 3 5V rail.
    - Graceful mock fallback when running in --text mode or off-Pi (e.g., on Mac).
    """

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled and Motor is not None)
        self._lock = threading.Lock()
        self._body_dir = None
        if self.enabled:
            self.body = Motor(**BODY_PINS)
            self.mouth = Motor(**MOUTH_PINS)
        else:
            self.body = _DummyMotor()
            self.mouth = _DummyMotor()

    def _safe_body_direction(self, direction: str, speed: float = 1.0):
        """Switch body motor direction safely with a settle pause on reversal."""
        if not self.enabled:
            return
        if self._body_dir and self._body_dir != direction:
            self.body.stop()
            time.sleep(0.08)
        if direction == "forward":
            self.body.forward(speed)
        elif direction == "backward":
            self.body.backward(speed)
        self._body_dir = direction

    def _body_stop(self):
        if self.enabled:
            self.body.stop()
        self._body_dir = None

    def stop_all(self):
        with self._lock:
            self.mouth.stop()
            self._body_stop()

    def nod(self):
        """Quick tail flap to show Billy heard the wake word."""
        with self._lock:
            self._safe_body_direction("backward", 1.0)
            time.sleep(0.4)
            self._body_stop()

    def thinking_twitch(self):
        """Subtle, low-power tail twitch to show Billy is working on a tool."""
        if not self._lock.acquire(blocking=False):
            return  # skip if already moving (e.g., speaking)
        try:
            self._safe_body_direction("backward", 0.85)
            time.sleep(0.18)
            self._body_stop()
        finally:
            self._lock.release()

    def begin_speaking(self, pre_flap: bool = False):
        """Turn head out toward the user before audio starts."""
        self._lock.acquire()
        try:
            if pre_flap:
                self._safe_body_direction("backward", 1.0)
                time.sleep(0.28)
                self._body_stop()
                time.sleep(0.08)
            self._safe_body_direction("forward", 1.0)
            time.sleep(0.22)
        except Exception:
            self.mouth.stop()
            self._body_stop()
            self._lock.release()
            raise

    def set_mouth(self, is_open: bool):
        """Open or close the mouth while `begin_speaking` holds the lock."""
        if not self.enabled:
            return
        if is_open:
            self.mouth.backward(MOUTH_SPEED)
        else:
            self.mouth.stop()

    def end_speaking(self, post_wag: bool = False):
        """Finish speaking and release the motor lock."""
        try:
            self.mouth.stop()
            if post_wag:
                self._body_stop()
                time.sleep(0.1)
                self._safe_body_direction("backward", 1.0)
                time.sleep(0.32)
        finally:
            self.mouth.stop()
            self._body_stop()
            if self._lock.locked():
                self._lock.release()

    def emote(self, action: str) -> str:
        """
        Safe, brownout-protected physical animations Billy can trigger on demand.
        Actions: tail_wag, head_turn, excited, nod, double_take
        """
        act = (action or "tail_wag").strip().lower()
        if not self.enabled:
            print(f"[Hardware mock] Emote: {act}")
            return f"Performed emote: {act} (mock mode)."

        with self._lock:
            try:
                if act in ("tail_wag", "wag", "nod"):
                    self._safe_body_direction("backward", 1.0)
                    time.sleep(0.35)
                    self._body_stop()
                elif act in ("head_turn", "look", "turn"):
                    self._safe_body_direction("forward", 1.0)
                    time.sleep(0.7)
                    self._body_stop()
                elif act in ("excited", "happy", "dance"):
                    # Two brief tail flaps with pauses so Pi 3 power stays stable
                    for _ in range(2):
                        self._safe_body_direction("backward", 0.95)
                        time.sleep(0.22)
                        self._body_stop()
                        time.sleep(0.14)
                elif act == "double_take":
                    self._safe_body_direction("forward", 1.0)
                    time.sleep(0.35)
                    self._body_stop()
                    time.sleep(0.15)
                    self._safe_body_direction("forward", 1.0)
                    time.sleep(0.35)
                    self._body_stop()
                else:
                    self._safe_body_direction("backward", 0.95)
                    time.sleep(0.3)
                    self._body_stop()
                    act = "tail_wag"
            finally:
                self.mouth.stop()
                self._body_stop()
        return f"Performed emote: {act}."
