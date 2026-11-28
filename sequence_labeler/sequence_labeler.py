import numpy as np


def viterbi(observations, transitions, emissions, start=None):
    states = list(transitions)
    n, m = len(observations), len(states)
    start = start or [1.0 / m] * m
    dp = np.full((n, m), -np.inf)
    back = np.zeros((n, m), dtype=int)

    for j, state in enumerate(states):
        dp[0, j] = np.log(start[j] + 1e-12) + np.log(emissions[state].get(observations[0], 1e-12))

    for t in range(1, n):
        for j, state in enumerate(states):
            scores = dp[t - 1] + np.array(
                [np.log(transitions[states[i]].get(state, 1e-12)) for i in range(m)]
            )
            back[t, j] = int(np.argmax(scores))
            dp[t, j] = scores[back[t, j]] + np.log(emissions[state].get(observations[t], 1e-12))

    path = [int(np.argmax(dp[-1]))]
    for t in range(n - 1, 0, -1):
        path.append(back[t, path[-1]])
    return [states[i] for i in reversed(path)]
