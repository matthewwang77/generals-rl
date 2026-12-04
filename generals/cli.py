import argparse
import torch
from .engine import Env
from .bots import RandomBot, BaselineBot
from .replay import ReplayWriter
from .play import play_game
from . import bc


def _bot(name, seed):
    return {"random": RandomBot, "baseline": BaselineBot}[name](seed=seed)


def cmd_play(args):
    env = Env(size=args.size, seed=args.seed)
    w = ReplayWriter(args.replay)
    winner = play_game(env, _bot(args.p1, args.seed), _bot(args.p2, args.seed + 1),
                       writer=w, max_steps=args.max_steps)
    w.close()
    print(f"winner={winner} turns={env.turn} replay={args.replay}")


def cmd_gen_dataset(args):
    X, y = bc.generate_dataset(
        lambda: Env(size=args.size, seed=args.seed),
        lambda: _bot(args.bot, args.seed),
        lambda: _bot(args.opponent, args.seed + 1),
        games=args.games, path=args.out, max_steps=args.max_steps,
    )
    print(f"saved {X.shape[0]} samples to {args.out}")


def cmd_train(args):
    bc.train(args.data, epochs=args.epochs, out=args.out)
    print(f"saved model to {args.out}")


def cmd_eval(args):
    model = bc.PolicyNet(size=args.size)
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    rate = bc.evaluate(model, games=args.games, opponent=args.opponent,
                       size=args.size, seed=args.seed)
    print(f"win rate vs {args.opponent}: {rate:.2f}")


def cmd_dagger(args):
    expert = BaselineBot(seed=args.seed)
    opp = lambda: RandomBot(seed=args.seed + 1)
    model = bc.dagger(expert, opp, size=args.size, games=args.games,
                      iterations=args.iterations, epochs=args.epochs,
                      rollouts=args.rollouts, max_steps=args.max_steps,
                      seed=args.seed)
    torch.save(model.state_dict(), args.out)
    print(f"saved model to {args.out}")


def cmd_az_train(args):
    from . import az
    env_factory = lambda: Env(size=args.size, seed=args.seed, max_turns=args.max_turns)
    az.train_loop(env_factory, n_iters=args.iters, n_games=args.games,
                  n_sims=args.sims, epochs=args.epochs, size=args.size,
                  out=args.out, eval_games=args.eval_games,
                  warm_games=args.warm_games, warm_epochs=args.warm_epochs,
                  load=args.load, mode=args.mode)


def cmd_az_eval(args):
    from . import az
    net = az.AZNet(size=args.size)
    net.load_state_dict(torch.load(args.model, map_location="cpu"))
    env_factory = lambda: Env(size=args.size, seed=args.seed, max_turns=args.max_turns)
    rate = az.evaluate_az(net, lambda: _bot(args.opponent, args.seed + 1),
                          env_factory, n_games=args.games, n_sims=args.sims,
                          size=args.size)
    print(f"AZ win rate vs {args.opponent}: {rate:.2f}")


def cmd_human(args):
    from . import human
    env = Env(size=args.size, seed=args.seed)
    bot = _bot(args.opponent, args.seed + 1)
    human.human_play(env, bot, replay_path=args.replay)


def cmd_serve(args):
    from . import serve
    serve.GAME = serve.Game(size=args.size, seed=args.seed, opponent=args.opponent)
    serve.run(port=args.port)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("play")
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--p1", default="baseline")
    p.add_argument("--p2", default="random")
    p.add_argument("--replay", default="out.jsonl")
    p.add_argument("--max-steps", type=int, default=None)
    p.set_defaults(func=cmd_play)

    p = sub.add_parser("gen_dataset")
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bot", default="baseline")
    p.add_argument("--opponent", default="random")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--out", default="data.npz")
    p.add_argument("--max-steps", type=int, default=2000)
    p.set_defaults(func=cmd_gen_dataset)

    p = sub.add_parser("train")
    p.add_argument("--data", default="data.npz")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--out", default="model.pt")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval")
    p.add_argument("--model", required=True)
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--opponent", default="random")
    p.add_argument("--games", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("dagger")
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--games", type=int, default=6)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--rollouts", type=int, default=8)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=8000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="model.pt")
    p.set_defaults(func=cmd_dagger)

    p = sub.add_parser("az_train")
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--sims", type=int, default=25)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--eval-games", type=int, default=10)
    p.add_argument("--max-turns", type=int, default=250)
    p.add_argument("--out", default="az_model.pt")
    p.add_argument("--warm-games", type=int, default=50)
    p.add_argument("--warm-epochs", type=int, default=5)
    p.add_argument("--load", default=None, help="从已有模型继续训练（跳过预热）")
    p.add_argument("--mode", default="vs_baseline",
                   choices=["vs_baseline", "vs_random", "vs_pass", "self"],
                   help="课程学习：vs_pass → vs_random → vs_baseline；self=自对弈")
    p.set_defaults(func=cmd_az_train)

    p = sub.add_parser("az_eval")
    p.add_argument("--model", required=True)
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--opponent", default="baseline")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--sims", type=int, default=50)
    p.add_argument("--max-turns", type=int, default=200)
    p.set_defaults(func=cmd_az_eval)

    p = sub.add_parser("human")
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--opponent", default="baseline")
    p.add_argument("--replay", default="human_game.jsonl")
    p.set_defaults(func=cmd_human)

    p = sub.add_parser("serve")
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--opponent", default="baseline")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
