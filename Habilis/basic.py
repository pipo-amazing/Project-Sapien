
import math


def activation(x, a=1.2, b=0.0, c=0.35):
    z = max(0.0, x - b)
    return (a * z) / (1.0 + c * z)


def decay(value, dt, tau):
    return value * math.exp(-dt / tau)


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))
