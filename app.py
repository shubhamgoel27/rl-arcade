import streamlit as st
from core.progress import (
    load_progress,
    LEVEL_INFO,
    ACHIEVEMENTS,
    get_rank,
    is_level_unlocked,
)

# ---------------------------------------------------------------------------
# Navigation setup (Streamlit MPA v2)
# ---------------------------------------------------------------------------
GAME_ICONS = {
    "CartPole": "🎯", "Breakout": "🧱", "Pong": "🏓",
    "Pac-Man": "👾", "Snake": "🐍", "Custom": "🔧",
}

# Pre-build st.Page objects so hub_page can reference them for st.switch_page
LEVEL_PAGES = {
    1: st.Page("pages/1_Level_1_The_RL_Loop.py", title="Level 1: The RL Loop", icon="🎯"),
    2: st.Page("pages/2_Level_2_Learning_To_Play.py", title="Level 2: Learning to Play", icon="🧱"),
    3: st.Page("pages/3_Level_3_Hyperparameter_Game.py", title="Level 3: HP Game", icon="🏓"),
    4: st.Page("pages/4_Level_4_Reward_Hacking.py", title="Level 4: Reward Hacking", icon="👾"),
    5: st.Page("pages/5_Level_5_Swarm_Intelligence.py", title="Level 5: Swarm Intelligence", icon="🐍"),
    6: st.Page("pages/6_Level_6_Build_Your_Arena.py", title="Level 6: Build Your Arena", icon="🔧"),
}


def hub_page():
    """Main hub page — level select, progress, XP."""

    # ---- Custom CSS ----
    st.markdown(
        """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&display=swap');
    .arcade-title {
        font-family: 'Press Start 2P', monospace;
        font-size: 2.4rem; text-align: center;
        background: linear-gradient(90deg, #00d4aa, #7b2ff7, #ff2e63, #00d4aa);
        background-size: 300% 300%;
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        animation: gradient-shift 4s ease infinite;
        padding: 0.5rem 0 0.2rem 0; letter-spacing: 2px;
    }
    .arcade-subtitle {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.75rem; text-align: center; color: #888; margin-bottom: 2rem;
    }
    @keyframes gradient-shift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .level-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        border: 1px solid #2a2a4a; border-radius: 14px;
        padding: 1.4rem 1.2rem; margin-bottom: 0.5rem;
        transition: transform 0.2s, box-shadow 0.2s;
        position: relative; overflow: hidden;
    }
    .level-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 25px rgba(0, 212, 170, 0.15);
        cursor: pointer;
    }
    .level-card.locked { opacity: 0.45; filter: grayscale(60%); cursor: not-allowed; }
    .level-card.completed {
        border-color: #00d4aa;
        box-shadow: 0 0 12px rgba(0, 212, 170, 0.20);
    }
    .level-num { font-family: 'Press Start 2P', monospace; font-size: 0.65rem; color: #00d4aa; margin-bottom: 0.4rem; }
    .level-name { font-size: 1.15rem; font-weight: 700; color: #e0e0e0; margin-bottom: 0.25rem; }
    .level-game { font-size: 0.85rem; color: #aaa; margin-bottom: 0.6rem; }
    .level-xp {
        display: inline-block; background: rgba(0, 212, 170, 0.12);
        color: #00d4aa; font-size: 0.75rem; font-weight: 600;
        padding: 0.2rem 0.55rem; border-radius: 6px; margin-right: 0.4rem;
    }
    .level-badge { display: inline-block; font-size: 0.72rem; font-weight: 600; padding: 0.2rem 0.55rem; border-radius: 6px; }
    .badge-complete { background: rgba(0, 212, 170, 0.15); color: #00d4aa; }
    .badge-unlocked { background: rgba(123, 47, 247, 0.15); color: #b388ff; }
    .badge-locked { background: rgba(255, 255, 255, 0.06); color: #666; }
    .game-icon { font-size: 2.2rem; position: absolute; top: 1rem; right: 1rem; opacity: 0.25; }
    .xp-display { font-family: 'Press Start 2P', monospace; font-size: 1.5rem; text-align: center; color: #00d4aa; }
    .rank-display { font-family: 'Press Start 2P', monospace; font-size: 0.7rem; text-align: center; color: #7b2ff7; margin-top: 0.3rem; }
    .achievement-pill {
        display: inline-block; background: #1a1a2e; border: 1px solid #2a2a4a;
        border-radius: 8px; padding: 0.3rem 0.6rem; margin: 0.2rem; font-size: 0.78rem;
    }
    .run-entry {
        background: #1a1a2e; border-radius: 8px; padding: 0.6rem 0.8rem;
        margin-bottom: 0.5rem; font-size: 0.8rem; border-left: 3px solid #7b2ff7;
    }
    </style>
    """,
        unsafe_allow_html=True,
    )

    # ---- Load progress ----
    progress = load_progress()
    total_xp = progress.get("xp", 0)
    rank = get_rank(total_xp)
    completed_levels = progress.get("levels_completed", [])
    earned_achievements = progress.get("achievements", [])
    runs = progress.get("runs", [])

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown('<div class="xp-display">⚡ {:,} XP</div>'.format(total_xp), unsafe_allow_html=True)
        st.markdown(f'<div class="rank-display">{rank}</div>', unsafe_allow_html=True)
        st.markdown("---")

        total_levels = len(LEVEL_INFO)
        completed_count = len(completed_levels)
        pct = completed_count / total_levels if total_levels else 0
        st.caption("OVERALL PROGRESS")
        st.progress(pct, text=f"{completed_count} / {total_levels} levels")

        st.markdown("---")
        st.caption("QUICK STATS")
        c1, c2 = st.columns(2)
        c1.metric("Runs", len(runs))
        c2.metric("Achievements", f"{len(earned_achievements)}/{len(ACHIEVEMENTS)}")

        max_xp = sum(info["xp"] for info in LEVEL_INFO.values())
        c3, c4 = st.columns(2)
        avg_dur = round(sum(r["duration_s"] for r in runs) / len(runs), 1) if runs else 0
        c3.metric("Avg Duration", f"{avg_dur}s")
        c4.metric("Max XP", f"{max_xp:,}")

        st.markdown("---")
        st.caption("ACHIEVEMENTS")
        if earned_achievements:
            pills = "".join(
                f'<span class="achievement-pill">{ACHIEVEMENTS.get(a, {}).get("icon", "🏅")} {ACHIEVEMENTS.get(a, {}).get("name", a)}</span>'
                for a in earned_achievements
            )
            st.markdown(pills, unsafe_allow_html=True)
        else:
            st.markdown("_No achievements yet — start training!_")

        st.markdown("---")
        st.caption("RECENT RUNS")
        if runs:
            for run in reversed(runs[-5:]):
                ts = run.get("timestamp", "")[:16].replace("T", " ")
                st.markdown(
                    f'<div class="run-entry"><strong>Lvl {run["level"]}</strong> · {run["game"]}<br>{ts} · {run["duration_s"]}s</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown("_No runs recorded yet._")

    # ---- Title ----
    st.markdown('<div class="arcade-title">RL ARCADE</div>', unsafe_allow_html=True)
    st.markdown('<div class="arcade-subtitle">LEARN REINFORCEMENT LEARNING BY PLAYING</div>', unsafe_allow_html=True)

    # ---- Level grid ----
    level_nums = sorted(LEVEL_INFO.keys())
    for row_start in range(0, len(level_nums), 3):
        cols = st.columns(3, gap="medium")
        for idx, col in enumerate(cols):
            level_idx = row_start + idx
            if level_idx >= len(level_nums):
                break

            lvl = level_nums[level_idx]
            info = LEVEL_INFO[lvl]
            unlocked = is_level_unlocked(lvl)
            completed = lvl in completed_levels
            game_icon = GAME_ICONS.get(info["game"], "🎮")

            if completed:
                card_class = "level-card completed"
                status_html = '<span class="level-badge badge-complete">COMPLETE</span>'
            elif unlocked:
                card_class = "level-card"
                status_html = '<span class="level-badge badge-unlocked">READY</span>'
            else:
                card_class = "level-card locked"
                status_html = '<span class="level-badge badge-locked">LOCKED</span>'

            with col:
                st.markdown(
                    f'<div class="{card_class}">'
                    f'<span class="game-icon">{game_icon}</span>'
                    f'<div class="level-num">LEVEL {lvl}</div>'
                    f'<div class="level-name">{info["name"]}</div>'
                    f'<div class="level-game">{info["game"]}</div>'
                    f'<span class="level-xp">+{info["xp"]} XP</span> {status_html}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if unlocked or completed:
                    label = "Replay" if completed else "Start"
                    if st.button(
                        f"{label} Level {lvl}",
                        key=f"btn_lvl_{lvl}",
                        use_container_width=True,
                    ):
                        st.switch_page(LEVEL_PAGES[lvl])
                else:
                    st.button(
                        f"Locked",
                        key=f"btn_lvl_{lvl}",
                        disabled=True,
                        use_container_width=True,
                    )

    # ---- Footer ----
    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#555; font-size:0.75rem;'>"
        "RL Arcade · Built with Streamlit & PufferLib · Train agents. Earn XP. Master RL."
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Build navigation
# ---------------------------------------------------------------------------
pages = {
    "Home": [
        st.Page(hub_page, title="RL Arcade", icon="🕹️", default=True),
    ],
    "Levels": list(LEVEL_PAGES.values()),
}

st.set_page_config(page_title="RL Arcade", page_icon="🕹️", layout="wide")
pg = st.navigation(pages)
pg.run()
