from gpiozero import Motor
from time import sleep

body = Motor(forward=5, backward=6, enable=12)  # Motor A: forward = head out

try:
    for duration in [1.0, 1.5, 2.0, 2.5]:
        print(f"Head out (full speed 1.0) for {duration}s...")
        body.forward(1.0)
        sleep(duration)
        body.stop()
        print("Relaxing for 2s...")
        sleep(2.0)
finally:
    body.stop()
    print("Done!")
