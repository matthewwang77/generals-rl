from .engine import P1


def play_game(env, a1, a2, writer=None, max_steps=None):
    """Play until done; a1 is P1, a2 is P2. Returns winner (None if truncated)."""
    steps = 0
    while not env.done:
        if max_steps is not None and steps >= max_steps:
            break
        p = env.current_player()
        a = a1.act(env) if p == P1 else a2.act(env)
        if writer is not None:
            writer.write_turn(env, p, a)
        env.step(a)
        steps += 1
    return env.winner
