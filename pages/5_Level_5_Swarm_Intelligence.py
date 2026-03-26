"""Level 5: Swarm Intelligence — Snake (multi-agent RL)."""

import streamlit as st
import numpy as np

from core.trainer import make_train_config, run_training, run_random_episodes, get_env_info
from core.renderer import plot_training_curves, plot_snake_grid, plot_reward_distribution
from core.concepts import CONCEPTS
from core.progress import complete_level, record_run, is_level_unlocked
from core.lesson import render_theory

LEVEL = 5
ENV_NAME = "puffer_snake"
concept = CONCEPTS[LEVEL]

# ---------------------------------------------------------------------------
# 1. Header + lock check + skip
# ---------------------------------------------------------------------------
st.title(f"Level {LEVEL}: {concept['title']}")
st.caption("Environment: **Snake** | XP Reward: 500 | Explore multi-agent RL & emergent behavior")

if not is_level_unlocked(LEVEL):
    st.warning("This level is locked. Complete Level 4 first!")
    if st.button("Skip ahead (unlock anyway)", key="skip_l5"):
        from core.progress import load_progress, save_progress
        data = load_progress()
        for prev in range(1, LEVEL):
            if prev not in data["levels_completed"]:
                data["levels_completed"].append(prev)
        save_progress(data)
        st.rerun()
    st.stop()

st.markdown(
    "What happens when hundreds of agents share the same brain? Complex collective "
    "behavior emerges from simple individual rules -- no coordination required."
)
st.divider()

# ---------------------------------------------------------------------------
# 2. The Game
# ---------------------------------------------------------------------------
with st.expander("About Snake", expanded=True):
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

# -- Snake Environment Explorer --
st.subheader("Snake Environment Explorer")

st.markdown("""
PufferLib's Snake is a massively multi-agent environment. By default it runs
**4096 agents** simultaneously on a shared grid! Each agent receives an
**11x11 local observation** (121 values) centered on its head, encoding:

| Value | Meaning |
|-------|---------|
| 0     | Empty cell |
| 1     | Food |
| 2     | Snake body (own or other) |

All agents **share the same neural network** (parameter sharing). Each snake
acts independently based on its local view, but the policy weights are identical.
This is analogous to weight tying in transformers.
""")

try:
    info = get_env_info(ENV_NAME)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Obs per Agent", str(info["obs_shape"]))
    with col2:
        st.metric("Action Space", info["act_space"])
    with col3:
        st.metric("Num Agents", f"{info['num_agents']:,}")
except Exception as e:
    st.info(f"Could not load env info. Error: {e}")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Obs per Agent", "(121,)")
    with col2:
        st.metric("Action Space", "Discrete(4)")
    with col3:
        st.metric("Num Agents", "4,096")

# Visualize a sample observation
st.subheader("Sample Agent Observation")

if st.button("Generate random observation sample", key="sample_snake_obs"):
    try:
        episodes = run_random_episodes(ENV_NAME, num_episodes=1, max_steps=20)
        if episodes and episodes[0]["observations"]:
            obs = episodes[0]["observations"][-1]
            obs_array = np.array(obs)
            # Try to extract one agent's 11x11 grid
            if obs_array.size >= 121:
                single_obs = obs_array.flatten()[:121]
                fig = plot_snake_grid(single_obs)
                st.plotly_chart(fig, use_container_width=False)
                st.caption(
                    "One agent's 11x11 local view. "
                    "Dark = empty, Red = food, Blue = snake body."
                )
            else:
                st.write(f"Observation shape: {obs_array.shape}")
    except Exception as e:
        st.warning(f"Could not generate sample: {e}")
        # Show a synthetic example
        synthetic = np.zeros((11, 11), dtype=np.int8)
        synthetic[5, 5] = 2  # Agent head (center)
        synthetic[5, 4] = 2  # Body
        synthetic[5, 3] = 2  # Body
        synthetic[3, 7] = 1  # Food
        synthetic[8, 2] = 1  # Food
        fig = plot_snake_grid(synthetic)
        st.plotly_chart(fig, use_container_width=False)
        st.caption("Synthetic example: Blue = snake body, Red = food, Dark = empty.")

# -- Agent Count Experiment --
st.subheader("Agent Count Experiment")

st.markdown("""
How does the number of agents affect learning? More snakes means more competition
for food, more collisions, and richer emergent dynamics -- but also a harder
optimization problem.
""")

col_a, col_b = st.columns(2)

with col_a:
    num_snakes = st.select_slider(
        "Number of Snakes",
        options=[16, 64, 128, 256],
        value=64,
        key="num_snakes",
        help="More snakes = more competition. Watch how behavior changes!",
    )

with col_b:
    num_food = st.slider(
        "Number of Food Items",
        min_value=4, max_value=128, value=32, step=4,
        key="num_food",
        help="Food scarcity drives competition. Low food + many snakes = cutthroat.",
    )

# Show the food-per-snake ratio
ratio = num_food / num_snakes
scarcity = "Abundant" if ratio > 1.0 else "Balanced" if ratio > 0.3 else "Scarce"
st.info(
    f"**Config:** {num_snakes} snakes, {num_food} food items | "
    f"Food per snake: {ratio:.2f} ({scarcity})"
)

# -- Training --
st.subheader("Train the Swarm")

total_timesteps = st.select_slider(
    "Training timesteps",
    options=[50_000, 100_000, 200_000, 500_000],
    value=100_000,
    key="snake_steps",
)

env_overrides = {
    "env": {
        "num_snakes": num_snakes,
        "num_food": num_food,
    },
    "train": {"total_timesteps": total_timesteps},
}

if st.button("Train Snake Swarm", type="primary", key="train_snake"):
    config = make_train_config(ENV_NAME, overrides=env_overrides)

    progress_bar = st.progress(0, text="Initializing swarm...")
    chart_placeholder = st.empty()

    def on_progress(metrics, epoch, done):
        total = config["train"]["total_timesteps"]
        current = metrics.global_steps[-1] if metrics.global_steps else 0
        pct = min(current / total, 1.0)
        status = "Training complete!" if done else f"Epoch {epoch} | Step {current:,}/{total:,}"
        progress_bar.progress(pct, text=status)
        if len(metrics.epoch_rewards) >= 2:
            chart_placeholder.plotly_chart(
                plot_training_curves(metrics, title=f"Snake Swarm ({num_snakes} agents)"),
                use_container_width=True,
            )

    try:
        metrics = run_training(ENV_NAME, config, progress_callback=on_progress)

        final_return = metrics.epoch_rewards[-1] if metrics.epoch_rewards else 0
        st.success(
            f"Training complete in {metrics.total_time:.1f}s | "
            f"Final avg return: {final_return:.2f}"
        )

        # Record the run
        record_run(
            level=LEVEL,
            game="Snake",
            config={
                "num_snakes": num_snakes,
                "num_food": num_food,
                "total_timesteps": total_timesteps,
            },
            metrics={"final_return": final_return, "total_time": metrics.total_time},
            duration_s=metrics.total_time,
        )

        # Reward distribution
        if metrics.epoch_rewards:
            st.plotly_chart(
                plot_reward_distribution(
                    metrics.epoch_rewards,
                    title=f"Return Distribution ({num_snakes} snakes)",
                ),
                use_container_width=True,
            )

        # Check for positive learning signal
        if metrics.epoch_rewards and len(metrics.epoch_rewards) >= 4:
            first_quarter = np.mean(metrics.epoch_rewards[:len(metrics.epoch_rewards) // 4])
            last_quarter = np.mean(metrics.epoch_rewards[-len(metrics.epoch_rewards) // 4:])
            improvement = last_quarter - first_quarter
            if improvement > 0:
                st.success(
                    f"Positive learning signal detected! "
                    f"Improvement: {first_quarter:.2f} -> {last_quarter:.2f} (+{improvement:.2f})"
                )
            else:
                st.warning(
                    f"No clear learning signal yet. "
                    f"Early avg: {first_quarter:.2f}, Late avg: {last_quarter:.2f}. "
                    "Try more timesteps or adjust food/snake ratio."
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
st.header("Challenge: Train with 64+ Snakes")

st.markdown("""
Successfully train with **64 or more snakes** and achieve any positive learning signal
(the agent improves over the course of training).

**Tips:**
- Start with more food to make learning easier, then reduce it.
- 64 snakes is a good balance between emergent behavior and trainability.
- Watch the reward curve -- even a small upward trend counts as learning!
""")

if st.button("Complete Level 5", key="complete_l5"):
    from core.progress import load_progress
    data = load_progress()
    runs = [r for r in data.get("runs", []) if r.get("level") == LEVEL]
    qualifying = [
        r for r in runs
        if r.get("config", {}).get("num_snakes", 0) >= 64
    ]
    if qualifying:
        complete_level(LEVEL)
        st.success(
            f"Level 5 Complete! Trained with {qualifying[-1]['config']['num_snakes']} snakes. "
            "Swarm Lord unlocked!"
        )
        st.balloons()
    else:
        st.warning(
            "No qualifying runs found. Train with at least 64 snakes first!"
        )
