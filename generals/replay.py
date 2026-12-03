import json


class ReplayWriter:
    def __init__(self, path):
        self.f = open(path, "w")

    def write_turn(self, env, a1, a2):
        st = env.get_state()
        rec = {
            "turn": st["turn"],
            "a1": a1,
            "a2": a2,
            "owner": st["owner"].tolist(),
            "army": st["army"].tolist(),
            "city": st["city"].tolist(),
            "general": st["general"].tolist(),
        }
        self.f.write(json.dumps(rec) + "\n")

    def close(self):
        self.f.close()
