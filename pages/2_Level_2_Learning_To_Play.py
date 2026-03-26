"""Level 2: Learning to Play — Breakout (PPO deep dive)."""

import streamlit as st
import numpy as np
import time

from core.trainer import make_train_config, run_training, run_random_episodes, get_env_info
from core.renderer import plot_training_curves, plot_reward_distribution
from core.concepts import CONCEPTS
from core.progress import complete_level, record_run, is_level_unlocked
from core.lesson import render_theory

# ---------------------------------------------------------------------------
# 1. Header & lock check
# ---------------------------------------------------------------------------
st.title("Level 2: Learning to Play")
st.markdown("**Game:** Breakout  |  **XP Reward:** 200")

if not is_level_unlocked(2):
    st.warning("Complete Level 1 first!")
    if st.button("Skip anyway (unlock Level 2)"):
        from core.progress import complete_level as _cl
        _cl(1)  # mark Level 1 complete so Level 2 unlocks
        st.rerun()
    st.stop()

st.markdown(
    "PPO is the workhorse behind modern RL breakthroughs -- from game-playing agents to "
    "RLHF for large language models. In this level you will learn how PPO works by training "
    "an agent to play Breakout."
)
st.divider()

level_content = CONCEPTS[2]

# ---------------------------------------------------------------------------
# 2. The Game
# ---------------------------------------------------------------------------
with st.expander("About Breakout", expanded=True):
    st.markdown(level_content["game_context"])
    st.subheader("Why This Game?")
    st.markdown(level_content["why_this_game"])

st.divider()

# ---------------------------------------------------------------------------
# 3. The Big Idea
# ---------------------------------------------------------------------------
st.header("The Big Idea")
st.info(level_content["analogy"])

st.divider()

# ---------------------------------------------------------------------------
# 4. Theory Deep Dive
# ---------------------------------------------------------------------------
render_theory(level_content)

# ---------------------------------------------------------------------------
# 5. Key Concepts Reference
# ---------------------------------------------------------------------------
with st.expander("Key Concepts Reference"):
    concept_md = "| Concept | Description |\n|---------|-------------|\n"
    for name, desc in level_content["key_concepts"]:
        concept_md += f"| **{name}** | {desc} |\n"
    st.markdown(concept_md)

# ---------------------------------------------------------------------------
# 6. What to Watch For
# ---------------------------------------------------------------------------
st.header("What to Watch For")
watch_items = "\n".join(f"- {item}" for item in level_content["watch_for"])
st.success(watch_items)

st.divider()

# ---------------------------------------------------------------------------
# 7. Interactive Experiments
# ---------------------------------------------------------------------------
st.header("Interactive Experiments")

# --- Observation Explorer ---
st.subheader("Observation Explorer")
st.markdown(
    "Before training, let's see what the agent actually *sees*. "
    "We'll create a Breakout environment and inspect its observation space."
)

ENV_NAME = "puffer_breakout"

if st.button("Inspect Breakout environment"):
    with st.spinner("Creating environment..."):
        try:
            info = get_env_info(ENV_NAME)
            col1, col2, col3 = st.columns(3)
            col1.metric("Observation Shape", str(info["obs_shape"]))
            col2.metric("Action Space", info["act_space"])
            col3.metric("Num Agents", info["num_agents"])
            st.code(f"Observation space: {info['obs_space']}", language="text")
        except Exception as e:
            st.error(f"Could not create environment: {e}")

with st.expander("Run random episodes to see raw observations"):
    num_eps = st.slider("Number of random episodes", 1, 10, 3, key="obs_explorer_eps")
    if st.button("Run random agent", key="run_random"):
        with st.spinner("Running random episodes..."):
            try:
                episodes = run_random_episodes(ENV_NAME, num_episodes=num_eps, max_steps=200)
                rewards = [ep["total_reward"] for ep in episodes]
                lengths = [ep["length"] for ep in episodes]

                c1, c2 = st.columns(2)
                c1.metric("Avg Random Reward", f"{np.mean(rewards):.2f}")
                c2.metric("Avg Episode Length", f"{np.mean(lengths):.0f}")

                st.plotly_chart(
                    plot_reward_distribution(rewards, title="Random Agent Reward Distribution"),
                    use_container_width=True,
                )
                st.info(
                    "A random agent scores very low. Let's see if PPO can do better!"
                )
            except Exception as e:
                st.error(f"Error running random episodes: {e}")

st.divider()

# --- Train Your Agent ---
st.subheader("Train Your Agent")
st.markdown(
    "Adjust the PPO hyperparameters below and hit **Start Training**. "
    "Watch how each parameter affects learning."
)

col_left, col_right = st.columns(2)

with col_left:
    total_timesteps = st.slider(
        "Total timesteps",
        min_value=100_000,
        max_value=1_000_000,
        value=300_000,
        step=50_000,
        help="How many environment steps to train for. More steps = more learning, but slower.",
    )
    learning_rate = st.select_slider(
        "Learning rate",
        options=[1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1],
        value=0.01,
        help="Step size for policy updates. Too high = unstable, too low = slow.",
    )

with col_right:
    clip_coef = st.slider(
        "Clip coefficient (epsilon)",
        min_value=0.05,
        max_value=0.50,
        value=0.20,
        step=0.05,
        help="PPO clipping range. Smaller = more conservative updates.",
    )
    ent_coef = st.select_slider(
        "Entropy coefficient",
        options=[0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
        value=0.01,
        help="Encourages exploration. Higher = more random exploration.",
    )

# ---------------------------------------------------------------------------
# Training with live progress
# ---------------------------------------------------------------------------
if st.button("Start Training", type="primary", key="train_btn"):
    overrides = {
        "train": {
            "total_timesteps": total_timesteps,
            "learning_rate": learning_rate,
            "clip_coef": clip_coef,
            "ent_coef": ent_coef,
        },
    }

    config = make_train_config(ENV_NAME, overrides=overrides)

    progress_bar = st.progress(0, text="Preparing training...")
    status_text = st.empty()
    chart_placeholder = st.empty()
    metrics_cols = st.columns(4)

    start_time = time.time()

    def progress_callback(metrics, epoch, done):
        pct = min(metrics.global_steps[-1] / total_timesteps, 1.0) if metrics.global_steps else 0
        progress_bar.progress(pct, text=f"Epoch {epoch} — {pct:.0%} complete")

        if metrics.epoch_rewards:
            metrics_cols[0].metric("Latest Return", f"{metrics.epoch_rewards[-1]:.2f}")
        if metrics.epoch_sps:
            metrics_cols[1].metric("Steps/sec", f"{metrics.epoch_sps[-1]:,.0f}")
        if metrics.epoch_policy_loss:
            metrics_cols[2].metric("Policy Loss", f"{metrics.epoch_policy_loss[-1]:.4f}")
        if metrics.epoch_entropy:
            metrics_cols[3].metric("Entropy", f"{metrics.epoch_entropy[-1]:.4f}")

        if done or epoch % 5 == 0:
            chart_placeholder.plotly_chart(
                plot_training_curves(metrics, title="Breakout Training Progress"),
                use_container_width=True,
            )

    try:
        with st.spinner("Training PPO agent on Breakout..."):
            metrics = run_training(ENV_NAME, config, progress_callback=progress_callback)

        elapsed = time.time() - start_time
        progress_bar.progress(1.0, text="Training complete!")

        # Record run
        run_config = {
            "total_timesteps": total_timesteps,
            "learning_rate": learning_rate,
            "clip_coef": clip_coef,
            "ent_coef": ent_coef,
        }
        final_metrics = {
            "final_reward": metrics.epoch_rewards[-1] if metrics.epoch_rewards else 0,
            "avg_reward": float(np.mean(metrics.epoch_rewards[-10:])) if metrics.epoch_rewards else 0,
            "max_reward": float(np.max(metrics.epoch_rewards)) if metrics.epoch_rewards else 0,
        }
        record_run(level=2, game="Breakout", config=run_config, metrics=final_metrics, duration_s=elapsed)

        # Store metrics in session state for the challenge check
        st.session_state["level2_metrics"] = metrics
        st.session_state["level2_avg_reward"] = final_metrics["avg_reward"]

        st.success(f"Training finished in {elapsed:.1f}s!")

    except Exception as e:
        st.error(f"Training failed: {e}")
        st.exception(e)

st.divider()

# ---------------------------------------------------------------------------
# 8. Going Deeper
# ---------------------------------------------------------------------------
with st.expander("Going Deeper"):
    deeper_items = "\n".join(f"- {item}" for item in level_content["going_deeper"])
    st.markdown(deeper_items)

st.divider()

# ---------------------------------------------------------------------------
# 9. Challenge: avg episode return > 5
# ---------------------------------------------------------------------------
st.header("Challenge: Brick Breaker")
st.markdown(
    """
    **Goal:** Get an average episode return greater than **5** over the last 10 epochs.

    Any positive learning signal counts — Breakout is a hard environment, so even modest
    improvement over a random agent is a real achievement.
    """
)

avg_reward = st.session_state.get("level2_avg_reward", None)

if avg_reward is not None:
    if avg_reward > 5:
        st.success(f"Challenge complete! Average reward: {avg_reward:.2f} > 5")
        st.balloons()
        if complete_level(2):
            st.toast("Level 2 complete! +200 XP", icon="🧱")
    else:
        st.warning(
            f"Average reward: {avg_reward:.2f} — not quite there yet. "
            "Try increasing timesteps, adjusting the learning rate, or tuning clip/entropy."
        )
else:
    st.info("Train an agent above to attempt the challenge.")

st.divider()

# ---------------------------------------------------------------------------
# 10. Code Peek — PPO loss calculation
# ---------------------------------------------------------------------------
with st.expander("Code Peek: PPO Loss Calculation", expanded=False):
    st.markdown(
        r"""
### PPO Loss — Explained

The PPO objective has three components that are combined into one loss:

**1. Policy (Actor) Loss — the clipped surrogate objective**

```
ratio = pi_new(a|s) / pi_old(a|s)       # How much the policy changed
surr1 = ratio * advantage                # Vanilla policy gradient
surr2 = clip(ratio, 1-eps, 1+eps) * advantage  # Clipped version
policy_loss = -min(surr1, surr2)         # Take the pessimistic bound
```

The `clip` prevents the policy from changing too much in a single update.
If `ratio` drifts beyond $[1-\epsilon, 1+\epsilon]$, the gradient is zeroed out.
This is PPO's key stability trick.

**2. Value (Critic) Loss — standard regression loss**

```
value_pred = V(s)                        # Network's value estimate
value_loss = (value_pred - returns)^2    # MSE against actual returns
```

The value function learns to predict future returns. This is identical to
a regression head in supervised learning — no RL tricks here.

**3. Entropy Bonus — exploration incentive**

```
entropy = -sum(pi(a|s) * log(pi(a|s)))  # Shannon entropy of the policy
entropy_loss = -ent_coef * entropy       # Negative because we maximize entropy
```

Higher entropy = more uniform action distribution = more exploration.
Without this, the policy collapses to always picking one action.

**Combined Loss:**

```
loss = policy_loss + vf_coef * value_loss + entropy_loss
```

Typical coefficients: `vf_coef=0.5`, `ent_coef=0.01`.
"""
    )

    st.markdown(
        """
**Key intuition:** PPO is just supervised learning with a changing dataset.
Each epoch, you collect trajectories, compute advantages, then do a few
gradient steps on the clipped objective. The clipping is what makes it
*proximal* — it keeps each update close to the previous policy.
"""
    )
