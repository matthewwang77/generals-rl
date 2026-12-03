from .engine import P1


def play_game(env, a1, a2, writer=None):
    """Play until done; a1 is P1, a2 is P2. Returns winner."""
    while not env.done:
        p = env.current_player()
        a = a1.act(env) if p == P1 else a2.act(env)
        if writer is not None:
            writer.write_turn(env, p, a)
        env.step(a)
    return env.winner
