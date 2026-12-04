import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from .engine import Env, P1, P2
from .bots import BaselineBot, RandomBot

HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Generals 对战</title>
<style>
  body { font-family: system-ui, sans-serif; background: #111; color: #eee; margin: 16px; }
  #board { display: grid; gap: 2px; margin: 12px 0; }
  .cell { width: 44px; height: 44px; display: flex; align-items: center;
          justify-content: center; font-size: 12px; font-weight: bold; position: relative;
          cursor: pointer; border: 2px solid transparent; }
  .mtn { background: #444; }
  .p1 { background: #c0392b; }
  .p2 { background: #2980b9; }
  .neutral { background: #1c1c1c; }
  .city::after { content: "▣"; position: absolute; top: 0; right: 2px; font-size: 10px; color: #f1c40f; }
  .general::before { content: "♛"; position: absolute; top: -2px; left: 2px; color: #f1c40f; }
  .sel { border-color: #f1c40f; }
  .mine { box-shadow: inset 0 0 0 2px rgba(255,255,255,0.25); }
  #info { margin: 8px 0; font-size: 14px; }
  .pc { display: inline-block; padding: 4px 10px; margin-right: 10px; border: 1px solid #444; border-radius: 5px; }
</style>
</head>
<body>
<h1>Generals 对战（你=红方，bot=蓝方）</h1>
<div id="info">加载中…</div>
<div id="lb"></div>
<div id="board"></div>
<div style="color:#999; font-size:12px">点一个你的格子选中，再按 WASD/方向键移动。Q 取消选中。</div>
<script>
let state = null, sel = null;
const N = 10, DIRS = [[-1,0],[1,0],[0,-1],[0,1]];

async function getState() {
  const r = await fetch('/state'); state = await r.json(); render();
}
async function sendMove(action) {
  await fetch('/move', {method:'POST', body: JSON.stringify({action})});
  await getState();
}

function render() {
  const o = state.owner, a = state.army;
  const board = document.getElementById('board');
  board.style.gridTemplateColumns = `repeat(${N}, 44px)`;
  board.innerHTML = '';
  for (let r=0; r<N; r++) for (let c=0; c<N; c++) {
    const d = document.createElement('div');
    const own = o[r][c];
    d.className = 'cell ' + (own === -1 ? 'mtn' : own === 1 ? 'p1' : own === 2 ? 'p2' : 'neutral');
    if (state.city[r][c]) d.classList.add('city');
    if (state.general[r][c]) d.classList.add('general');
    if (own === 1) d.classList.add('mine');
    if (sel && sel[0]===r && sel[1]===c) d.classList.add('sel');
    d.textContent = a[r][c] || '';
    d.onclick = () => {
      if (own === 1) { sel = (sel && sel[0]===r && sel[1]===c) ? null : [r,c]; render(); }
    };
    board.appendChild(d);
  }
  document.getElementById('lb').innerHTML =
    `<span class="pc" style="color:#c0392b">红 兵力 ${totalArmy(1)} · land ${totalLand(1)}</span>` +
    `<span class="pc" style="color:#2980b9">蓝 兵力 ${totalArmy(2)} · land ${totalLand(2)}</span>`;
  document.getElementById('info').textContent =
    state.done ? (state.winner === 1 ? '你赢了！' : state.winner === 2 ? 'bot 赢了' : '和棋')
               : (state.player === 1 ? '轮到你走' : 'bot 思考中…');
}
function totalArmy(p) { let s=0; for (let r=0;r<N;r++) for (let c=0;c<N;c++) if (state.owner[r][c]===p) s+=state.army[r][c]; return s; }
function totalLand(p) { let s=0; for (let r=0;r<N;r++) for (let c=0;c<N;c++) if (state.owner[r][c]===p) s++; return s; }

document.addEventListener('keydown', async e => {
  if (!state || state.done || state.player !== 1) return;
  const keyMap = {w:0, s:1, a:2, d:3, ArrowUp:0, ArrowDown:1, ArrowLeft:2, ArrowRight:3};
  const k = e.key;
  if (k === 'q' || k === 'Q') { sel = null; render(); return; }
  if (!(k in keyMap)) return;
  e.preventDefault();
  if (!sel) return;
  const [r, c] = sel;
  const d = keyMap[k];
  const action = (r * N + c) * 4 + d;
  await sendMove(action);
});

getState();
</script>
</body>
</html>
"""


class Game:
    def __init__(self, size=10, seed=0, opponent="baseline"):
        self.env = Env(size=size, seed=seed)
        self.bot = {"baseline": BaselineBot, "random": RandomBot}[opponent](seed=seed + 1)

    def state(self):
        return {
            "owner": self.env.owner.tolist(),
            "army": self.env.army.tolist(),
            "city": self.env.city.tolist(),
            "general": self.env.general.tolist(),
            "turn": self.env.turn,
            "done": self.env.done,
            "winner": self.env.winner,
            "player": self.env.current_player(),
        }


GAME = Game()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self._send(200, "text/html", HTML)
        elif self.path == "/state":
            self._send(200, "application/json", json.dumps(GAME.state()))
        else:
            self._send(404, "text/plain", "not found")

    def do_POST(self):
        if self.path == "/move":
            length = int(self.headers.get("Content-Length", 0))
            action = json.loads(self.rfile.read(length))["action"]
            p = GAME.env.current_player()
            if p == P1 and not GAME.env.done:
                GAME.env.step_one(action)
                if not GAME.env.done:
                    GAME.env.step_one(GAME.bot.act(GAME.env, P2))
            self._send(200, "application/json", json.dumps(GAME.state()))
        else:
            self._send(404, "text/plain", "not found")

    def _send(self, code, ctype, body):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def run(port=8000):
    print(f"在浏览器打开 http://localhost:{port} 开始对战")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
