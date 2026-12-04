from .engine import EMPTY, P1, P2, MOUNTAIN


def render(env):
    def cell(r, c):
        o = env.owner[r, c]
        a = env.army[r, c]
        if o == MOUNTAIN:
            return '#'
        if env.general[r, c]:
            return ('R*' if o == P1 else 'B*') + str(a)
        if env.city[r, c]:
            if o == EMPTY:
                return 'C' + str(a)
            return ('Rc' if o == P1 else 'Bc') + str(a)
        if o == P1:
            return 'R' + str(a)
        if o == P2:
            return 'B' + str(a)
        return '.'
    for r in range(env.size):
        print(' '.join(f'{cell(r, c):<6}' for c in range(env.size)))
    print()


def human_play(env, bot, replay_path=None):
    from .replay import ReplayWriter

    writer = ReplayWriter(replay_path) if replay_path else None
    print('你是红方(R)。R=你的地 R*=你的将军 Rc=你的城堡  C=中立城堡  B=蓝方(bot)  #=山  .=空地')
    print('走法格式：行 列 方向。方向 u=上 d=下 l=左 r=右。例：1 1 r 表示 (1,1) 往右。q 退出。\n')
    while not env.done:
        render(env)
        a1 = _input_move(env, P1)
        if a1 is None:
            print('已退出（本局不完整，不会保存）')
            if writer:
                writer.close()
            return
        a2 = bot.act(env, P2)
        if writer:
            writer.write_turn(env, a1, a2)
        env.step(a1, a2)
    render(env)
    w = env.winner
    print('胜者：', '你（红方）' if w == P1 else ('bot（蓝方）' if w == P2 else '和棋'))
    if writer:
        writer.close()
        print(f'回放已存到 {replay_path}')


def _input_move(env, player):
    acts = env.legal_actions(player)
    if not acts:
        return None
    dmap = {'u': 0, 'd': 1, 'l': 2, 'r': 3}
    while True:
        s = input('你的走法 > ').strip()
        if s.lower() in ('q', 'quit', 'exit'):
            return None
        parts = s.split()
        if len(parts) != 3:
            print('格式：行 列 方向（如 1 1 r）')
            continue
        try:
            r, c = int(parts[0]), int(parts[1])
            d = dmap[parts[2].lower()]
        except (ValueError, KeyError):
            print('方向用 u/d/l/r')
            continue
        a = (r * env.size + c) * 4 + d
        if a in acts:
            return a
        print('非法走法（那格不是你的 / 兵力<2 / 目标是山）。再试')
