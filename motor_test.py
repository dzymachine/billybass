from gpiozero import Motor
from time import sleep

motor_a = Motor(forward=5, backward=6, enable=12)   # AO1 / AO2 (Green + Blue)
motor_b = Motor(forward=19, backward=26, enable=13) # BO1 / BO2 (Red + White)

print("1. Motor A (Green/Blue) FORWARD at full speed...")
motor_a.forward(1.0)
sleep(0.8)
motor_a.stop()
sleep(2)

print("2. Motor A (Green/Blue) BACKWARD at full speed...")
motor_a.backward(1.0)
sleep(0.8)
motor_a.stop()
sleep(2)

print("3. Motor B (Red/White) FORWARD at full speed...")
motor_b.forward(1.0)
sleep(0.8)
motor_b.stop()
sleep(2)

print("4. Motor B (Red/White) BACKWARD at full speed...")
motor_b.backward(1.0)
sleep(0.8)
motor_b.stop()
print("Done!")
