import json


class ReplayWriter:
    def __init__(self, path):
        self.f = open(path, "w")

    def write_turn(self, env, player, action):
        st = env.get_state()
        rec = {
            "turn": st["turn"],
            "player": player,
            "action": action,
            "owner": st["owner"].tolist(),
            "army": st["army"].tolist(),
            "city": st["city"].tolist(),
            "general": st["general"].tolist(),
        }
        self.f.write(json.dumps(rec) + "\n")

    def close(self):
        self.f.close()
