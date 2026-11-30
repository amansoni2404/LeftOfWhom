from leftofwhom.m1_prompting.prompts import stated_frame, user_message


def test_stated_frame_parses_declared_line_only():
    assert stated_frame("Perspective: camera\nThe cat is left.", "car") == "relative"
    assert stated_frame("Perspective: Car\nFrom the car's view...", "car") == "intrinsic"
    assert stated_frame("**Perspective: the car**\n...", "car") == "intrinsic"
    assert stated_frame("Perspective: observer\n...", "car") == "relative"
    # Loose jargon without the declared line is not counted (the v1 failure mode).
    assert stated_frame("The car's own frame, which is a relative frame of reference.", "car") == "none"
    assert stated_frame("Perspective: the dog\n...", "car") == "none"


def test_viewpoint_first_mentions_relatum():
    msg = user_message("viewpoint_first", "A cat is left of a car.", "Where is the cat?", "car")
    assert '"Perspective: car"' in msg and '"Perspective: camera"' in msg
