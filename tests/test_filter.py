from engines.digital_ink.engine import DigitalInkEngine

engine = DigitalInkEngine()

points = [

    (100, 100),

    (101, 98),

    (102, 103),

    (103, 99),

    (104, 101),

]

print()

print("Original → Filtered")

print("--------------------")

for x, y in points:

    sx, sy = engine.smooth_point(x, y)

    print(
        f"({x:3},{y:3})  -->  ({sx:3},{sy:3})"
    )