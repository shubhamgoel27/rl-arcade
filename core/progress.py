import json
import os
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent.parent / "data"
PROGRESS_FILE = DATA_DIR / "progress.json"

ACHIEVEMENTS = {
    "first_training": {"name": "First Steps", "desc": "Complete your first training run", "icon": "🎯"},
    "cartpole_master": {"name": "Balance Master", "desc": "Solve CartPole (Level 1)", "icon": "⚖️"},
    "brick_breaker": {"name": "Brick Breaker", "desc": "Train a Breakout agent (Level 2)", "icon": "🧱"},
    "hp_whisperer": {"name": "HP Whisperer", "desc": "Beat default config in HP tuning (Level 3)", "icon": "🎛️"},
    "reward_engineer": {"name": "Reward Engineer", "desc": "Shape rewards in Pac-Man (Level 4)", "icon": "🏗️"},
    "swarm_lord": {"name": "Swarm Lord", "desc": "Train multi-agent Snake (Level 5)", "icon": "🐍"},
    "env_architect": {"name": "Env Architect", "desc": "Build and solve a custom env (Level 6)", "icon": "🔧"},
    "speed_demon": {"name": "Speed Demon", "desc": "Train an agent in under 30 seconds", "icon": "⚡"},
    "experimenter": {"name": "Experimenter", "desc": "Complete 10 training runs total", "icon": "🔬"},
}

LEVEL_INFO = {
    1: {"name": "The RL Loop", "game": "CartPole", "xp": 100, "achievement": "cartpole_master",
        "page": "pages/1_Level_1_The_RL_Loop.py"},
    2: {"name": "Learning to Play", "game": "Breakout", "xp": 200, "achievement": "brick_breaker",
        "page": "pages/2_Level_2_Learning_To_Play.py"},
    3: {"name": "The Hyperparameter Game", "game": "Pong", "xp": 300, "achievement": "hp_whisperer",
        "page": "pages/3_Level_3_Hyperparameter_Game.py"},
    4: {"name": "Reward Hacking", "game": "Pac-Man", "xp": 400, "achievement": "reward_engineer",
        "page": "pages/4_Level_4_Reward_Hacking.py"},
    5: {"name": "Swarm Intelligence", "game": "Snake", "xp": 500, "achievement": "swarm_lord",
        "page": "pages/5_Level_5_Swarm_Intelligence.py"},
    6: {"name": "Build Your Arena", "game": "Custom", "xp": 500, "achievement": "env_architect",
        "page": "pages/6_Level_6_Build_Your_Arena.py"},
}


def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"xp": 0, "achievements": [], "levels_completed": [], "runs": []}


def save_progress(data):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS_FILE, "w") as f:
        json.dump(data, f, indent=2)


def add_xp(amount):
    data = load_progress()
    data["xp"] += amount
    save_progress(data)
    return data["xp"]


def unlock_achievement(achievement_id):
    data = load_progress()
    if achievement_id not in data["achievements"]:
        data["achievements"].append(achievement_id)
        save_progress(data)
        return True
    return False


def complete_level(level_num):
    data = load_progress()
    if level_num not in data["levels_completed"]:
        data["levels_completed"].append(level_num)
        info = LEVEL_INFO[level_num]
        data["xp"] += info["xp"]
        if info["achievement"] not in data["achievements"]:
            data["achievements"].append(info["achievement"])
        save_progress(data)
        return True
    return False


def record_run(level, game, config, metrics, duration_s):
    data = load_progress()
    run = {
        "level": level,
        "game": game,
        "config": config,
        "metrics": metrics,
        "duration_s": round(duration_s, 1),
        "timestamp": datetime.now().isoformat(),
    }
    data["runs"].append(run)

    # First training run achievement
    if "first_training" not in data["achievements"]:
        data["achievements"].append("first_training")

    # Speed demon
    if duration_s < 30 and "speed_demon" not in data["achievements"]:
        data["achievements"].append("speed_demon")

    # Experimenter
    if len(data["runs"]) >= 10 and "experimenter" not in data["achievements"]:
        data["achievements"].append("experimenter")

    save_progress(data)
    return run


def is_level_unlocked(level_num):
    if level_num == 1:
        return True
    data = load_progress()
    return (level_num - 1) in data["levels_completed"]


def get_rank(xp):
    ranks = [
        (0, "Novice Agent"),
        (100, "Apprentice Learner"),
        (300, "Policy Explorer"),
        (600, "Gradient Surfer"),
        (1000, "Reward Shaper"),
        (1500, "RL Practitioner"),
        (2000, "RL Master"),
    ]
    rank = ranks[0][1]
    for threshold, name in ranks:
        if xp >= threshold:
            rank = name
    return rank
