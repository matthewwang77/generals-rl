from .engine import P1, P2, MOVES_PER_TURN


def play_game(env, a1, a2, writer=None, max_steps=None):
    """Play until done; a1 is P1, a2 is P2. Returns winner (None if truncated)."""
    steps = 0
    while not env.done:
        if max_steps is not None and steps >= max_steps:
            break
        for _ in range(MOVES_PER_TURN):  # two move-rounds per turn
            move1 = a1.act(env, P1)
            move2 = a2.act(env, P2)
            if writer is not None:
                writer.write_turn(env, move1, move2)
            env.step(move1, move2)
            if env.done:
                break
        steps += 1
    return env.winner
