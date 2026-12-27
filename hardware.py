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
    Thread-safe, brownout-conscious, non-blocking motor controller for Billy Bass on Raspberry Pi 3.

    Latency & brownout design:
    - Body and mouth locks are separated so head turns never block audio playback or mouth sync.
    - `nod_async`, `begin_speaking_async`, and `end_speaking_async` return in <1ms so motors
      move in parallel with audio (saving 220-580ms before speech and 420ms after speech).
    - `interrupt_speaking()` snaps the mouth shut in <1ms for instant barge-in.
    - Direction reversals on the body motor still include an 80ms stop/settle pause to avoid
      inductive/shoot-through spikes on the Pi 3 5V rail.
    - Graceful mock fallback when running in --text mode or off-Pi (e.g., on Mac).
    """

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled and Motor is not None)
        self._body_lock = threading.Lock()
        self._mouth_lock = threading.Lock()
        self._body_dir: str | None = None
        self._speaking = False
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
        self._speaking = False
        with self._mouth_lock:
            self.mouth.stop()
        with self._body_lock:
            self._body_stop()

    def close(self):
        """Stop motors and release GPIO pins cleanly (safe before os.execv hot-reload)."""
        self.stop_all()
        if not self.enabled:
            return
        for dev in (self.mouth, self.body):
            close_fn = getattr(dev, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def nod(self):
        """Quick tail flap to show Billy heard the wake word (blocking)."""
        with self._body_lock:
            self._safe_body_direction("backward", 1.0)
            time.sleep(0.32)
            self._body_stop()

    def nod_async(self):
        """Non-blocking wake-word tail flap so mic listening starts with 0ms delay."""
        if not self.enabled:
            return
        threading.Thread(target=self.nod, daemon=True).start()

    def thinking_twitch(self):
        """Subtle, low-power tail twitch to show Billy is working on a tool."""
        if not self.enabled or not self._body_lock.acquire(blocking=False):
            return
        try:
            self._safe_body_direction("backward", 0.85)
            time.sleep(0.16)
            self._body_stop()
        finally:
            self._body_lock.release()

    def _turn_head_out(self, pre_flap: bool = False):
        with self._body_lock:
            if not self._speaking:
                return
            if pre_flap:
                self._safe_body_direction("backward", 1.0)
                time.sleep(0.22)
                self._body_stop()
                time.sleep(0.08)
                if not self._speaking:
                    return
            self._safe_body_direction("forward", 1.0)

    def begin_speaking(self, pre_flap: bool = False):
        """Turn head out toward the user (synchronous, legacy compatibility)."""
        self._speaking = True
        self._turn_head_out(pre_flap=pre_flap)

    def begin_speaking_async(self, pre_flap: bool = False):
        """
        Start turning Billy's head out in parallel while audio begins immediately.
        Eliminates 220-580ms of dead air before the first syllable.
        """
        self._speaking = True
        if not self.enabled:
            return
        threading.Thread(
            target=self._turn_head_out,
            kwargs={"pre_flap": pre_flap},
            daemon=True,
        ).start()

    def set_mouth(self, is_open: bool):
        """Open or close the mouth immediately (never blocked by body motor)."""
        if not self.enabled:
            return
        with self._mouth_lock:
            if is_open:
                self.mouth.backward(MOUTH_SPEED)
            else:
                self.mouth.stop()

    def interrupt_speaking(self):
        """Instant <1ms mouth snap-shut on user barge-in."""
        self._speaking = False
        if not self.enabled:
            return
        with self._mouth_lock:
            self.mouth.stop()
        # Keep head turned briefly if user is mid-sentence; body releases on end_speaking

    def _finish_speaking_body(self, post_wag: bool = False):
        with self._body_lock:
            if self._speaking:
                return  # a new utterance started before cleanup ran
            if post_wag:
                self._body_stop()
                time.sleep(0.08)
                if not self._speaking:
                    self._safe_body_direction("backward", 1.0)
                    time.sleep(0.26)
            self._body_stop()

    def end_speaking(self, post_wag: bool = False):
        """Finish speaking (synchronous)."""
        self._speaking = False
        with self._mouth_lock:
            self.mouth.stop()
        self._finish_speaking_body(post_wag=post_wag)

    def end_speaking_async(self, post_wag: bool = False):
        """Snap mouth shut immediately and relax/wag body asynchronously (0ms listen delay)."""
        self._speaking = False
        with self._mouth_lock:
            self.mouth.stop()
        if not self.enabled:
            return
        threading.Thread(
            target=self._finish_speaking_body,
            kwargs={"post_wag": post_wag},
            daemon=True,
        ).start()

    def emote(self, action: str) -> str:
        """
        Safe, brownout-protected physical animations Billy can trigger on demand.
        Actions: tail_wag, head_turn, excited, nod, double_take
        """
        act = (action or "tail_wag").strip().lower()
        if not self.enabled:
            print(f"[Hardware mock] Emote: {act}")
            return f"Performed emote: {act} (mock mode)."

        with self._body_lock:
            try:
                if act in ("tail_wag", "wag", "nod"):
                    self._safe_body_direction("backward", 1.0)
                    time.sleep(0.32)
                    self._body_stop()
                elif act in ("head_turn", "look", "turn"):
                    self._safe_body_direction("forward", 1.0)
                    time.sleep(0.65)
                    self._body_stop()
                elif act in ("excited", "happy", "dance"):
                    for _ in range(2):
                        self._safe_body_direction("backward", 0.95)
                        time.sleep(0.20)
                        self._body_stop()
                        time.sleep(0.12)
                elif act == "double_take":
                    self._safe_body_direction("forward", 1.0)
                    time.sleep(0.32)
                    self._body_stop()
                    time.sleep(0.12)
                    self._safe_body_direction("forward", 1.0)
                    time.sleep(0.32)
                    self._body_stop()
                else:
                    self._safe_body_direction("backward", 0.95)
                    time.sleep(0.28)
                    self._body_stop()
                    act = "tail_wag"
            finally:
                with self._mouth_lock:
                    self.mouth.stop()
                self._body_stop()
        return f"Performed emote: {act}."
