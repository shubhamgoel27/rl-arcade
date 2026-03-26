"""Level 1: The RL Loop -- CartPole via PufferLib."""

import time
import numpy as np
import streamlit as st

from core.concepts import CONCEPTS
from core.renderer import plot_cartpole_state, plot_reward_distribution, plot_training_curves
from core.trainer import run_random_episodes, make_train_config, run_training
from core.progress import complete_level, record_run, load_progress, LEVEL_INFO
from core.lesson import render_theory

level = CONCEPTS[1]
level_info = LEVEL_INFO[1]

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
for key, default in {
    "random_episodes": None,
    "train_metrics": None,
    "train_config": None,
    "train_duration": None,
    "training_in_progress": False,
    "level1_complete": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------------------------------------------------------------------
# 1. Header
# ---------------------------------------------------------------------------
st.title("Level 1: The RL Loop")
st.markdown(f"**Game:** {level_info['game']}  |  **XP Reward:** {level_info['xp']}")
st.markdown(
    "Welcome to your first RL training run. Learn the fundamental reinforcement-learning "
    "loop -- observe, act, collect reward, repeat -- by training a PPO agent to balance "
    "a pole on a cart."
)
st.divider()

# ---------------------------------------------------------------------------
# 2. The Game
# ---------------------------------------------------------------------------
with st.expander("About CartPole", expanded=True):
    st.markdown(level["game_context"])
    st.subheader("Why This Game?")
    st.markdown(level["why_this_game"])

st.divider()

# ---------------------------------------------------------------------------
# 3. The Big Idea
# ---------------------------------------------------------------------------
st.header("The Big Idea")
st.info(level["analogy"])

st.divider()

# ---------------------------------------------------------------------------
# 4. Theory Deep Dive
# ---------------------------------------------------------------------------
render_theory(level)

# ---------------------------------------------------------------------------
# 5. Key Concepts Reference
# ---------------------------------------------------------------------------
with st.expander("Key Concepts Reference"):
    concept_md = "| Concept | Description |\n|---------|-------------|\n"
    for name, desc in level["key_concepts"]:
        concept_md += f"| **{name}** | {desc} |\n"
    st.markdown(concept_md)

# ---------------------------------------------------------------------------
# 6. What to Watch For
# ---------------------------------------------------------------------------
st.header("What to Watch For")
watch_items = "\n".join(f"- {item}" for item in level["watch_for"])
st.success(watch_items)

st.divider()

# ---------------------------------------------------------------------------
# 7. Interactive Experiments
# ---------------------------------------------------------------------------
st.header("Interactive Experiments")

# --- Random Agent Demo ---
st.subheader("Random Agent Demo")
st.markdown(
    "Before training anything, let's see how a **random** agent performs. "
    "It picks left or right with equal probability at every step."
)

if st.button("Run Random Agent (5 episodes)", key="btn_random"):
    with st.spinner("Running 5 random episodes..."):
        try:
            episodes = run_random_episodes("puffer_cartpole", num_episodes=5, max_steps=500)
            st.session_state.random_episodes = episodes
        except Exception as e:
            st.error(f"Error running random agent: {e}")

if st.session_state.random_episodes is not None:
    episodes = st.session_state.random_episodes
    rewards = [ep["total_reward"] for ep in episodes]
    lengths = [ep["length"] for ep in episodes]

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Reward", f"{np.mean(rewards):.1f}")
    col2.metric("Best Reward", f"{np.max(rewards):.1f}")
    col3.metric("Avg Length", f"{np.mean(lengths):.0f} steps")

    # Reward distribution
    fig_dist = plot_reward_distribution(rewards, title="Random Agent -- Reward Distribution")
    st.plotly_chart(fig_dist, use_container_width=True)

    # Show a few CartPole state snapshots from the best episode
    best_ep = episodes[int(np.argmax(rewards))]
    st.subheader("CartPole State Snapshots (best episode)")
    n_obs = len(best_ep["observations"])
    indices = np.linspace(0, n_obs - 1, min(4, n_obs), dtype=int)
    cols = st.columns(len(indices))
    for col, idx in zip(cols, indices):
        with col:
            st.caption(f"Step {idx}")
            fig = plot_cartpole_state(best_ep["observations"][idx])
            st.plotly_chart(fig, use_container_width=True, key=f"cp_snap_{idx}")

st.divider()

# --- Train Your Agent ---
st.subheader("Train Your Agent")
st.markdown("Tune the hyperparameters below, then hit **Start Training** to run PPO on CartPole.")

col_hp1, col_hp2, col_hp3 = st.columns(3)
with col_hp1:
    total_timesteps = st.slider(
        "Total Timesteps",
        min_value=50_000,
        max_value=500_000,
        value=200_000,
        step=50_000,
        help="More steps = longer training but potentially better performance.",
    )
with col_hp2:
    lr = st.select_slider(
        "Learning Rate",
        options=[1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.05, 0.1],
        value=0.05,
        help="How fast the policy updates. Too high = unstable, too low = slow.",
    )
with col_hp3:
    gamma = st.slider(
        "Gamma (discount)",
        min_value=0.80,
        max_value=0.999,
        value=0.95,
        step=0.005,
        format="%.3f",
        help="How much the agent values future rewards. Higher = more patient.",
    )

if st.button("Start Training", key="btn_train", disabled=st.session_state.training_in_progress):
    st.session_state.training_in_progress = True
    st.session_state.train_metrics = None

    progress_bar = st.progress(0, text="Preparing environment...")
    status_text = st.empty()

    def _progress_cb(metrics, epoch, done):
        if done:
            progress_bar.progress(1.0, text="Training complete!")
            return
        total = total_timesteps
        current = metrics.global_steps[-1] if metrics.global_steps else 0
        pct = min(current / total, 1.0)
        progress_bar.progress(pct, text=f"Epoch {epoch} -- {current:,}/{total:,} steps")
        if metrics.epoch_rewards:
            status_text.caption(
                f"Latest return: {metrics.epoch_rewards[-1]:.1f}  |  "
                f"SPS: {metrics.epoch_sps[-1]:.0f}" if metrics.epoch_sps else ""
            )

    try:
        args = make_train_config("puffer_cartpole", overrides={
            "train": {
                "total_timesteps": total_timesteps,
                "learning_rate": lr,
                "gamma": gamma,
            }
        })
        t0 = time.time()
        metrics = run_training("puffer_cartpole", args, progress_callback=_progress_cb)
        duration = time.time() - t0

        st.session_state.train_metrics = metrics
        st.session_state.train_config = {
            "total_timesteps": total_timesteps,
            "learning_rate": lr,
            "gamma": gamma,
        }
        st.session_state.train_duration = duration
    except Exception as e:
        st.error(f"Training failed: {e}")
    finally:
        st.session_state.training_in_progress = False

# Show training curves if we have results
if st.session_state.train_metrics is not None:
    metrics = st.session_state.train_metrics
    st.success(f"Training finished in {st.session_state.train_duration:.1f}s")

    fig = plot_training_curves(metrics)
    st.plotly_chart(fig, use_container_width=True)

    if metrics.epoch_rewards:
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Final Avg Return", f"{np.mean(metrics.epoch_rewards[-5:]):.1f}")
        col_m2.metric("Peak Return", f"{np.max(metrics.epoch_rewards):.1f}")
        col_m3.metric(
            "SPS",
            f"{np.mean(metrics.epoch_sps):.0f}" if metrics.epoch_sps else "N/A",
        )

st.divider()

# ---------------------------------------------------------------------------
# 8. Going Deeper
# ---------------------------------------------------------------------------
with st.expander("Going Deeper"):
    deeper_items = "\n".join(f"- {item}" for item in level["going_deeper"])
    st.markdown(deeper_items)

st.divider()

# ---------------------------------------------------------------------------
# 9. Challenge
# ---------------------------------------------------------------------------
st.header("Challenge")
st.markdown("**Get an average episode return > 200 to complete this level.**")

if st.button("Check Challenge", key="btn_challenge"):
    if st.session_state.train_metrics is None:
        st.warning("Train an agent first before checking the challenge.")
    else:
        metrics = st.session_state.train_metrics
        if not metrics.epoch_rewards:
            st.warning("No episode returns recorded. Try training for more steps.")
        else:
            avg_last = float(np.mean(metrics.epoch_rewards[-5:]))
            if avg_last > 200:
                newly_completed = complete_level(1)
                config_dict = st.session_state.train_config
                metrics_dict = {
                    "final_avg_return": avg_last,
                    "peak_return": float(np.max(metrics.epoch_rewards)),
                    "epochs": len(metrics.epoch_rewards),
                }
                record_run(
                    level=1,
                    game="CartPole",
                    config=config_dict,
                    metrics=metrics_dict,
                    duration_s=st.session_state.train_duration,
                )
                st.session_state.level1_complete = True

                st.balloons()
                st.success(
                    f"Level 1 Complete!  Avg return: {avg_last:.1f}  |  "
                    f"+{level_info['xp']} XP earned!"
                )
                if newly_completed:
                    st.info("Achievement unlocked: Balance Master")
            else:
                st.error(
                    f"Not quite -- avg return over last 5 epochs is {avg_last:.1f}. "
                    "Try increasing timesteps or tuning hyperparameters."
                )

st.divider()

# ---------------------------------------------------------------------------
# 10. Code Peek
# ---------------------------------------------------------------------------
with st.expander("Code Peek: What's happening under the hood?", expanded=False):
    st.markdown(
        "Here is the core PufferLib training loop that runs when you press **Start Training**. "
        "PufferLib wraps the standard PPO algorithm with efficient vectorized environments."
    )
    st.code(
        '''import pufferlib.pufferl as pufferl

# 1. Load config with sane defaults for CartPole
args = pufferl.load_config("puffer_cartpole")
args["train"]["total_timesteps"] = 200_000
args["train"]["learning_rate"] = 0.05
args["train"]["gamma"] = 0.95

# 2. Create vectorized environment + policy network
vecenv = pufferl.load_env("puffer_cartpole", args)
policy = pufferl.load_policy(args, vecenv)

# 3. Build the trainer (handles PPO internals)
trainer = pufferl.PuffeRL(
    config=dict(**args["train"], env="puffer_cartpole"),
    vecenv=vecenv,
    policy=policy,
)

# 4. The RL loop: evaluate -> train -> repeat
while trainer.global_step < args["train"]["total_timesteps"]:
    stats = trainer.evaluate()   # Rollout: collect trajectories
    logs  = trainer.train()      # PPO update: optimize policy
    print(f"Step {trainer.global_step}: return={logs.get('episode_return', 0):.1f}")

trainer.close()
''',
        language="python",
    )

    st.markdown(
        "**Key insight:** each `evaluate()` call rolls out the current policy in the "
        "environment to collect a batch of (state, action, reward) transitions. Then "
        "`train()` runs several epochs of PPO updates on that batch, clipping the "
        "policy ratio to keep updates stable."
    )
