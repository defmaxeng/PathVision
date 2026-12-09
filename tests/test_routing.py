"""Exit extraction from an OpenRouteService directions response."""
from backend.routing import extract_exits


def route(steps):
    coords = [[-122.0 + i * 0.001, 37.0] for i in range(20)]
    return {"features": [{"geometry": {"coordinates": coords},
                          "properties": {"segments": [{"steps": steps}]}}]}


def step(type_, distance, wp, instruction="", name="", exit_number=None):
    s = {"type": type_, "distance": distance, "way_points": [wp, wp + 1],
         "instruction": instruction, "name": name}
    if exit_number is not None:
        s["exit_number"] = exit_number
    return s


def test_keep_right_and_ramp_steps_are_exits():
    steps = [
        step(11, 1000, 0, "Head north"),
        step(6, 5000, 2, "Continue on I-280"),
        step(13, 300, 5, "Keep right onto the ramp", exit_number=23),
        step(1, 200, 8, "Turn right onto Main St"),
    ]
    exits = extract_exits(route(steps))
    assert [e["exit_number"] for e in exits] == [23]
    assert exits[0]["distance_m"] == 6000          # cumulative to the start of the step
    assert exits[0]["lon"] == route(steps)["features"][0]["geometry"]["coordinates"][5][0]


def test_falls_back_to_right_turns():
    steps = [step(6, 500, 0, "Continue"), step(1, 100, 3, "Turn right")]
    exits = extract_exits(route(steps))
    assert len(exits) == 1 and exits[0]["distance_m"] == 500
