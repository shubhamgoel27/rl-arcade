"""Level 4: Reward Hacking — Pac-Man (reward shaping)."""

import streamlit as st
import numpy as np

from core.trainer import make_train_config, run_training, run_random_episodes, get_env_info
from core.renderer import plot_training_curves, plot_reward_distribution
from core.concepts import CONCEPTS
from core.progress import complete_level, record_run, is_level_unlocked
from core.lesson import render_theory

LEVEL = 4
ENV_NAME = "puffer_pacman"
concept = CONCEPTS[LEVEL]

# ---------------------------------------------------------------------------
# 1. Header + lock check + skip
# ---------------------------------------------------------------------------
st.title(f"Level {LEVEL}: {concept['title']}")
st.caption("Environment: **Pac-Man** | XP Reward: 400 | Understand reward shaping & Goodhart's Law")

if not is_level_unlocked(LEVEL):
    st.warning("This level is locked. Complete Level 3 first!")
    if st.button("Skip ahead (unlock anyway)", key="skip_l4"):
        from core.progress import load_progress, save_progress
        data = load_progress()
        for prev in range(1, LEVEL):
            if prev not in data["levels_completed"]:
                data["levels_completed"].append(prev)
        save_progress(data)
        st.rerun()
    st.stop()

st.markdown(
    "The reward function is the soul of an RL agent. Get it right and the agent "
    "solves your problem; get it wrong and the agent solves a *different* problem "
    "-- brilliantly."
)
st.divider()

# ---------------------------------------------------------------------------
# 2. The Game
# ---------------------------------------------------------------------------
with st.expander("About Pac-Man", expanded=True):
    st.markdown(concept["game_context"])
    st.subheader("Why This Game?")
    st.markdown(concept["why_this_game"])

# ---------------------------------------------------------------------------
# 3. The Big Idea
# ---------------------------------------------------------------------------
st.header("The Big Idea")
st.info(concept["analogy"])

st.divider()

# ---------------------------------------------------------------------------
# 4. Theory Deep Dive
# ---------------------------------------------------------------------------
render_theory(concept)

# ---------------------------------------------------------------------------
# 5. Key Concepts Reference
# ---------------------------------------------------------------------------
with st.expander("Key Concepts Reference"):
    concept_md = "| Concept | Description |\n|---------|-------------|\n"
    for name, desc in concept["key_concepts"]:
        concept_md += f"| **{name}** | {desc} |\n"
    st.markdown(concept_md)

# ---------------------------------------------------------------------------
# 6. What to Watch For
# ---------------------------------------------------------------------------
st.header("What to Watch For")
watch_items = "\n".join(f"- {item}" for item in concept["watch_for"])
st.success(watch_items)

st.divider()

# ---------------------------------------------------------------------------
# 7. Interactive Experiments
# ---------------------------------------------------------------------------
st.header("Interactive Experiments")

# -- Pac-Man Environment Explorer --
st.subheader("Pac-Man Environment Explorer")

st.markdown("""
Pac-Man is a classic arcade game where an agent must eat dots while avoiding ghosts.
The observation is a **291-dimensional** vector encoding the maze layout, dot positions,
ghost positions and modes, power pellet status, and more.
The action space is **4 discrete** actions: up, down, left, right.
""")

try:
    info = get_env_info(ENV_NAME)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Observation Dims", str(info["obs_shape"]))
    with col2:
        st.metric("Action Space", info["act_space"])
    with col3:
        st.metric("Num Agents", info["num_agents"])
except Exception as e:
    st.info(f"Could not load env info (expected ~291 obs dims, 4 discrete actions). Error: {e}")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Observation Dims", "(291,)")
    with col2:
        st.metric("Action Space", "Discrete(4)")
    with col3:
        st.metric("Num Agents", 1)

# -- Reward Configuration --
st.subheader("Reward Configuration")

st.markdown("""
Pac-Man's environment has several parameters that affect difficulty and gameplay dynamics.
Changing these parameters **shapes the learning signal** -- ghosts that are frightened longer,
for instance, make it easier to earn ghost-eating rewards and can lead to very different
learned behaviors.
""")

col_a, col_b = st.columns(2)

with col_a:
    frightened_time = st.slider(
        "Frightened Time",
        min_value=10, max_value=100, value=35, step=5,
        help="How long ghosts stay frightened after a power pellet. "
             "Higher = easier to farm ghost kills (potential reward hack!).",
    )
    max_mode_changes = st.slider(
        "Max Mode Changes",
        min_value=1, max_value=10, value=6, step=1,
        help="Number of scatter/chase cycles before ghosts stay in chase mode permanently.",
    )

with col_b:
    scatter_mode_length = st.slider(
        "Scatter Mode Length",
        min_value=20, max_value=200, value=70, step=10,
        help="Duration of scatter mode (ghosts retreat to corners). "
             "Longer = more safe time to eat dots.",
    )
    chase_mode_length = st.slider(
        "Chase Mode Length",
        min_value=50, max_value=300, value=140, step=10,
        help="Duration of chase mode (ghosts actively pursue Pac-Man). "
             "Longer = more dangerous, fewer safe windows.",
    )

st.info(
    f"**Current config:** frightened={frightened_time}, "
    f"scatter={scatter_mode_length}, chase={chase_mode_length}, "
    f"mode_changes={max_mode_changes}"
)

# Show how these affect difficulty
easy_score = (frightened_time / 100) + (scatter_mode_length / 200) - (chase_mode_length / 300)
difficulty_label = "Easy" if easy_score > 0.5 else "Medium" if easy_score > 0.2 else "Hard"
st.markdown(f"**Estimated difficulty:** {difficulty_label} (score: {easy_score:.2f})")

# -- Training --
st.subheader("Train & Compare Behaviors")

st.markdown("""
Train Pac-Man with different environment configurations to see how parameter changes
affect what the agent learns. Does a long frightened time make the agent camp near
power pellets? Does a short chase mode make it ignore ghosts entirely?
""")

total_timesteps = st.select_slider(
    "Training timesteps",
    options=[50_000, 100_000, 200_000, 500_000],
    value=100_000,
    key="pacman_steps",
)

env_overrides = {
    "env": {
        "frightened_time": frightened_time,
        "max_mode_changes": max_mode_changes,
        "scatter_mode_length": scatter_mode_length,
        "chase_mode_length": chase_mode_length,
    },
    "train": {"total_timesteps": total_timesteps},
}

if st.button("Train Pac-Man", type="primary", key="train_pacman"):
    config = make_train_config(ENV_NAME, overrides=env_overrides)

    progress_bar = st.progress(0, text="Starting training...")
    chart_placeholder = st.empty()

    def on_progress(metrics, epoch, done):
        total = config["train"]["total_timesteps"]
        current = metrics.global_steps[-1] if metrics.global_steps else 0
        pct = min(current / total, 1.0)
        status = "Training complete!" if done else f"Epoch {epoch} | Step {current:,}/{total:,}"
        progress_bar.progress(pct, text=status)
        if len(metrics.epoch_rewards) >= 2:
            chart_placeholder.plotly_chart(
                plot_training_curves(metrics, title="Pac-Man Training"),
                use_container_width=True,
            )

    try:
        metrics = run_training(ENV_NAME, config, progress_callback=on_progress)

        st.success(
            f"Training complete in {metrics.total_time:.1f}s | "
            f"Final return: {metrics.epoch_rewards[-1]:.1f}" if metrics.epoch_rewards else
            f"Training complete in {metrics.total_time:.1f}s"
        )

        # Record the run
        final_return = metrics.epoch_rewards[-1] if metrics.epoch_rewards else 0
        record_run(
            level=LEVEL,
            game="Pac-Man",
            config={
                "frightened_time": frightened_time,
                "scatter_mode_length": scatter_mode_length,
                "chase_mode_length": chase_mode_length,
                "max_mode_changes": max_mode_changes,
                "total_timesteps": total_timesteps,
            },
            metrics={"final_return": final_return, "total_time": metrics.total_time},
            duration_s=metrics.total_time,
        )

        # Reward distribution
        if metrics.epoch_rewards:
            st.plotly_chart(
                plot_reward_distribution(metrics.epoch_rewards, title="Episode Return Distribution"),
                use_container_width=True,
            )

    except Exception as e:
        st.error(f"Training failed: {e}")
        st.exception(e)

st.divider()

# ---------------------------------------------------------------------------
# 8. Going Deeper
# ---------------------------------------------------------------------------
with st.expander("Going Deeper"):
    deeper_items = "\n".join(f"- {item}" for item in concept["going_deeper"])
    st.markdown(deeper_items)

# ---------------------------------------------------------------------------
# 9. Challenge
# ---------------------------------------------------------------------------
st.header("Challenge: Average Episode Return > 50")

st.markdown("""
Can you find a configuration that achieves an average episode return greater than **50**?

**Tips:**
- Longer frightened times make ghost-eating rewards easier to collect.
- But if it's *too* easy, the agent might never learn robust dot-eating behavior.
- Try multiple configs and compare the reward distributions.
""")

if st.button("Complete Level 4", key="complete_l4"):
    from core.progress import load_progress
    data = load_progress()
    runs = [r for r in data.get("runs", []) if r.get("level") == LEVEL]
    if runs:
        best_return = max(r.get("metrics", {}).get("final_return", 0) for r in runs)
        if best_return > 50:
            complete_level(LEVEL)
            st.success(f"Level 4 Complete! Best return: {best_return:.1f} > 50. Reward Engineer unlocked!")
            st.balloons()
        else:
            st.warning(
                f"Not quite! Best return so far: {best_return:.1f}. "
                "Try adjusting the environment parameters and training again."
            )
    else:
        st.warning("Run at least one training session first!")
