from ai_edge_litert.interpreter import Interpreter
import numpy as np
import cv2
import time
import math
from picamera2 import Picamera2
import RPi.GPIO as GPIO

SERVO_PIN = 7

CENTER = 90
DRY_ANGLE = 35
WET_ANGLE = 145

GPIO.setmode(GPIO.BCM)

GPIO.setup(SERVO_PIN, GPIO.OUT)

servo = GPIO.PWM(SERVO_PIN, 50)
servo.start(0)

current_angle = CENTER


def angle_to_duty(angle):
    return 2 + (angle / 18)


def move_servo_smooth(target_angle, duration=0.5, steps=25):
    global current_angle
    if target_angle == current_angle:
        return

    start_angle = current_angle
    delay = duration / steps

    for i in range(steps + 1):
        t = i / steps
        easing = (1 - math.cos(t * math.pi)) / 2
        angle = start_angle + (target_angle - start_angle) * easing
        servo.ChangeDutyCycle(angle_to_duty(angle))
        time.sleep(delay)

    time.sleep(0.3)
    servo.ChangeDutyCycle(0)
    current_angle = target_angle


IR_PIN = 17
GPIO.setup(IR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

interpreter = Interpreter(model_path="model.tflite")

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

model_shape = input_details[0]["shape"]

print("Model Shape:", model_shape)
print("Model Dtype:", input_details[0]["dtype"])

picam2 = Picamera2()
picam2.start()
time.sleep(1)

print("System Ready and waiting for Objects...")

try:
    while True:
        if GPIO.input(IR_PIN) == GPIO.LOW:
            # Object detected
            frame = picam2.capture_array()

            # Image processing
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (model_shape[2], model_shape[1]))
            input_img = np.expand_dims(resized, axis=-1)
            input_img = np.expand_dims(input_img, axis=0)
            input_img = input_img.astype(input_details[0]["dtype"])

            if input_details[0]["dtype"] == np.float32:
                input_img = input_img / 255.0

            # ML inference
            interpreter.set_tensor(input_details[0]["index"], input_img)
            interpreter.invoke()

            output = interpreter.get_tensor(output_details[0]["index"])[0]
            predicted_class = int(np.argmax(output))
            confidence = float(output[predicted_class])

            print("-----------------------------------")
            print("Prediction :", predicted_class)
            print("Confidence :", round(confidence, 3))
            print("RAW Output :", output)
            print("-----------------------------------")

            # Servo movement
            if predicted_class == 0:
                print("Result: DRY WASTE DETECTED!")
                move_servo_smooth(DRY_ANGLE)
            else:
                print("Result: WET WASTE DETECTED!")
                move_servo_smooth(WET_ANGLE)

            time.sleep(2)
            print("Returning to center....")
            move_servo_smooth(CENTER)

            # Wait for object to leave
            while GPIO.input(IR_PIN) == GPIO.LOW:
                time.sleep(0.2)

            print("Area Clear! Ready for next object.")

        else:
            time.sleep(0.1)

except KeyboardInterrupt:
    print("\nStopping....")

finally:
    try:
        move_servo_smooth(CENTER)
    except Exception as e:
        print("Servo positioning error:", e)

    try:
        servo.stop()
    except Exception as e:
        print("Servo stop error:", e)

    try:
        GPIO.cleanup()
    except Exception as e:
        print("GPIO Cleanup error:", e)

    try:
        picam2.close()
    except Exception as e:
        print("Camera close error:", e)

    print("Camera, IR Sensor, and GPIO released cleanly.")
