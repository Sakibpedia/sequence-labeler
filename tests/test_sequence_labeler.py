from sequence_labeler.sequence_labeler import viterbi


def test_viterbi_prefers_consistent_path():
    transitions = {"A": {"A": 0.9, "B": 0.1}, "B": {"A": 0.1, "B": 0.9}}
    emissions = {"A": {"x": 0.8, "y": 0.2}, "B": {"x": 0.2, "y": 0.8}}
    path = viterbi(["x", "x", "y", "y"], transitions, emissions)
    assert len(path) == 4 and path[0] == "A" and path[-1] == "B"
