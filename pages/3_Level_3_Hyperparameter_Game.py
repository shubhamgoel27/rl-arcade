"""Level 3: The Hyperparameter Game — Pong (HP tuning)."""

import streamlit as st
import numpy as np
import time

from core.trainer import make_train_config, run_training, get_env_info
from core.renderer import plot_training_curves, plot_comparison
from core.concepts import CONCEPTS
from core.progress import complete_level, record_run, is_level_unlocked
from core.lesson import render_theory

# ---------------------------------------------------------------------------
# 1. Header & lock check
# ---------------------------------------------------------------------------
st.title("Level 3: The Hyperparameter Game")
st.markdown("**Game:** Pong  |  **XP Reward:** 300")

if not is_level_unlocked(3):
    st.warning("Complete Level 2 first!")
    if st.button("Skip anyway (unlock Level 3)"):
        from core.progress import complete_level as _cl
        _cl(2)  # mark Level 2 complete so Level 3 unlocks
        st.rerun()
    st.stop()

st.markdown(
    "In RL, hyperparameters don't just affect speed -- they determine whether your agent "
    "learns at all. This level teaches you to read the signs and tune with purpose."
)
st.divider()

level_content = CONCEPTS[3]

# ---------------------------------------------------------------------------
# 2. The Game
# ---------------------------------------------------------------------------
with st.expander("About Pong", expanded=True):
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

# --- HP Explorer: Config A vs Config B ---
st.subheader("Hyperparameter Explorer")
st.markdown(
    "Set up two different configurations side-by-side and compare how they learn. "
    "**Config A** starts with sensible defaults. **Config B** starts with an alternative "
    "set -- tweak both and see what happens."
)

ENV_NAME = "puffer_pong"

# Shared timesteps for the comparison
compare_timesteps = st.slider(
    "Training timesteps (both configs)",
    min_value=100_000,
    max_value=1_000_000,
    value=300_000,
    step=50_000,
    key="compare_ts",
    help="Both configs will train for this many steps so the comparison is fair.",
)

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Config A (Defaults)")
    lr_a = st.select_slider(
        "Learning rate",
        options=[1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1],
        value=0.01,
        key="lr_a",
    )
    gamma_a = st.select_slider(
        "Gamma (discount)",
        options=[0.9, 0.95, 0.97, 0.99, 0.995, 0.999],
        value=0.99,
        key="gamma_a",
    )
    gae_lambda_a = st.select_slider(
        "GAE Lambda",
        options=[0.8, 0.9, 0.92, 0.95, 0.97, 0.99],
        value=0.95,
        key="gae_a",
    )
    clip_coef_a = st.slider(
        "Clip coefficient",
        min_value=0.05,
        max_value=0.50,
        value=0.20,
        step=0.05,
        key="clip_a",
    )
    ent_coef_a = st.select_slider(
        "Entropy coefficient",
        options=[0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
        value=0.01,
        key="ent_a",
    )

with col_b:
    st.subheader("Config B (Experimental)")
    lr_b = st.select_slider(
        "Learning rate",
        options=[1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1],
        value=3e-3,
        key="lr_b",
    )
    gamma_b = st.select_slider(
        "Gamma (discount)",
        options=[0.9, 0.95, 0.97, 0.99, 0.995, 0.999],
        value=0.95,
        key="gamma_b",
    )
    gae_lambda_b = st.select_slider(
        "GAE Lambda",
        options=[0.8, 0.9, 0.92, 0.95, 0.97, 0.99],
        value=0.9,
        key="gae_b",
    )
    clip_coef_b = st.slider(
        "Clip coefficient",
        min_value=0.05,
        max_value=0.50,
        value=0.10,
        step=0.05,
        key="clip_b",
    )
    ent_coef_b = st.select_slider(
        "Entropy coefficient",
        options=[0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
        value=0.02,
        key="ent_b",
    )

# ---------------------------------------------------------------------------
# Compare Configs — train both and show comparison
# ---------------------------------------------------------------------------
st.divider()

if st.button("Compare Configs", type="primary", key="compare_btn"):
    config_a_dict = {
        "learning_rate": lr_a, "gamma": gamma_a, "gae_lambda": gae_lambda_a,
        "clip_coef": clip_coef_a, "ent_coef": ent_coef_a,
    }
    config_b_dict = {
        "learning_rate": lr_b, "gamma": gamma_b, "gae_lambda": gae_lambda_b,
        "clip_coef": clip_coef_b, "ent_coef": ent_coef_b,
    }

    progress_bar = st.progress(0, text="Training Config A...")
    status_area = st.empty()
    chart_placeholder = st.empty()

    # --- Train Config A ---
    overrides_a = {"train": {**config_a_dict, "total_timesteps": compare_timesteps}}
    args_a = make_train_config(ENV_NAME, overrides=overrides_a)

    start_a = time.time()

    def cb_a(metrics, epoch, done):
        pct = min(metrics.global_steps[-1] / compare_timesteps, 1.0) if metrics.global_steps else 0
        progress_bar.progress(pct * 0.5, text=f"Config A — Epoch {epoch} ({pct:.0%})")

    try:
        metrics_a = run_training(ENV_NAME, args_a, progress_callback=cb_a)
        time_a = time.time() - start_a
    except Exception as e:
        st.error(f"Config A training failed: {e}")
        st.stop()

    # --- Train Config B ---
    progress_bar.progress(0.5, text="Training Config B...")
    overrides_b = {"train": {**config_b_dict, "total_timesteps": compare_timesteps}}
    args_b = make_train_config(ENV_NAME, overrides=overrides_b)

    start_b = time.time()

    def cb_b(metrics, epoch, done):
        pct = min(metrics.global_steps[-1] / compare_timesteps, 1.0) if metrics.global_steps else 0
        progress_bar.progress(0.5 + pct * 0.5, text=f"Config B — Epoch {epoch} ({pct:.0%})")

    try:
        metrics_b = run_training(ENV_NAME, args_b, progress_callback=cb_b)
        time_b = time.time() - start_b
    except Exception as e:
        st.error(f"Config B training failed: {e}")
        st.stop()

    progress_bar.progress(1.0, text="Comparison complete!")

    # --- Show comparison ---
    chart_placeholder.plotly_chart(
        plot_comparison(metrics_a, metrics_b, label_a="Config A", label_b="Config B"),
        use_container_width=True,
    )

    # Summary metrics
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Config A Results")
        avg_a = float(np.mean(metrics_a.epoch_rewards[-10:])) if metrics_a.epoch_rewards else 0
        max_a = float(np.max(metrics_a.epoch_rewards)) if metrics_a.epoch_rewards else 0
        st.metric("Avg Return (last 10)", f"{avg_a:.2f}")
        st.metric("Max Return", f"{max_a:.2f}")
        st.metric("Training Time", f"{time_a:.1f}s")

    with col2:
        st.subheader("Config B Results")
        avg_b = float(np.mean(metrics_b.epoch_rewards[-10:])) if metrics_b.epoch_rewards else 0
        max_b = float(np.max(metrics_b.epoch_rewards)) if metrics_b.epoch_rewards else 0
        st.metric("Avg Return (last 10)", f"{avg_b:.2f}")
        st.metric("Max Return", f"{max_b:.2f}")
        st.metric("Training Time", f"{time_b:.1f}s")

    winner = "Config A" if avg_a > avg_b else "Config B"
    st.info(f"**{winner}** achieved a higher average return!")

    # Record both runs
    record_run(level=3, game="Pong", config=config_a_dict,
               metrics={"avg_reward": avg_a, "max_reward": max_a}, duration_s=time_a)
    record_run(level=3, game="Pong", config=config_b_dict,
               metrics={"avg_reward": avg_b, "max_reward": max_b}, duration_s=time_b)

    # Store for challenge check
    st.session_state["level3_metrics_a"] = metrics_a
    st.session_state["level3_metrics_b"] = metrics_b
    st.session_state["level3_avg_a"] = avg_a
    st.session_state["level3_avg_b"] = avg_b

    # Individual training curves
    with st.expander("Detailed training curves"):
        tab1, tab2 = st.tabs(["Config A", "Config B"])
        with tab1:
            st.plotly_chart(
                plot_training_curves(metrics_a, title="Config A — Full Curves"),
                use_container_width=True,
            )
        with tab2:
            st.plotly_chart(
                plot_training_curves(metrics_b, title="Config B — Full Curves"),
                use_container_width=True,
            )

st.divider()

# --- Single Training Run ---
st.subheader("Single Training Run")
st.markdown("Want more control? Train a single config with all HP sliders.")

with st.expander("Configure and train a single run"):
    s_col1, s_col2 = st.columns(2)

    with s_col1:
        s_timesteps = st.slider(
            "Total timesteps",
            min_value=100_000,
            max_value=1_000_000,
            value=300_000,
            step=50_000,
            key="s_ts",
        )
        s_lr = st.select_slider(
            "Learning rate",
            options=[1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1],
            value=0.01,
            key="s_lr",
        )
        s_gamma = st.select_slider(
            "Gamma",
            options=[0.9, 0.95, 0.97, 0.99, 0.995, 0.999],
            value=0.99,
            key="s_gamma",
        )

    with s_col2:
        s_gae = st.select_slider(
            "GAE Lambda",
            options=[0.8, 0.9, 0.92, 0.95, 0.97, 0.99],
            value=0.95,
            key="s_gae",
        )
        s_clip = st.slider(
            "Clip coefficient",
            min_value=0.05,
            max_value=0.50,
            value=0.20,
            step=0.05,
            key="s_clip",
        )
        s_ent = st.select_slider(
            "Entropy coefficient",
            options=[0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
            value=0.01,
            key="s_ent",
        )

    if st.button("Start Single Training", key="single_train_btn"):
        single_config = {
            "learning_rate": s_lr, "gamma": s_gamma, "gae_lambda": s_gae,
            "clip_coef": s_clip, "ent_coef": s_ent, "total_timesteps": s_timesteps,
        }
        overrides = {"train": single_config}
        args = make_train_config(ENV_NAME, overrides=overrides)

        s_progress = st.progress(0, text="Training...")
        s_chart = st.empty()
        s_metrics_cols = st.columns(4)

        start = time.time()

        def single_cb(metrics, epoch, done):
            pct = min(metrics.global_steps[-1] / s_timesteps, 1.0) if metrics.global_steps else 0
            s_progress.progress(pct, text=f"Epoch {epoch} — {pct:.0%}")
            if metrics.epoch_rewards:
                s_metrics_cols[0].metric("Return", f"{metrics.epoch_rewards[-1]:.2f}")
            if metrics.epoch_sps:
                s_metrics_cols[1].metric("SPS", f"{metrics.epoch_sps[-1]:,.0f}")
            if metrics.epoch_policy_loss:
                s_metrics_cols[2].metric("Policy Loss", f"{metrics.epoch_policy_loss[-1]:.4f}")
            if metrics.epoch_entropy:
                s_metrics_cols[3].metric("Entropy", f"{metrics.epoch_entropy[-1]:.4f}")
            if done or epoch % 5 == 0:
                s_chart.plotly_chart(
                    plot_training_curves(metrics, title="Pong — Single Run"),
                    use_container_width=True,
                )

        try:
            metrics = run_training(ENV_NAME, args, progress_callback=single_cb)
            elapsed = time.time() - start
            s_progress.progress(1.0, text="Done!")

            avg_r = float(np.mean(metrics.epoch_rewards[-10:])) if metrics.epoch_rewards else 0
            record_run(
                level=3, game="Pong", config=single_config,
                metrics={"avg_reward": avg_r, "max_reward": float(np.max(metrics.epoch_rewards)) if metrics.epoch_rewards else 0},
                duration_s=elapsed,
            )
            st.session_state["level3_single_avg"] = avg_r
            st.success(f"Finished in {elapsed:.1f}s — Avg return (last 10): {avg_r:.2f}")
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
# 9. Challenge: Beat the Default
# ---------------------------------------------------------------------------
st.header("Challenge: Beat the Default")
st.markdown(
    """
    **Goal:** Train a configuration that reaches an average reward > **10** in fewer
    steps than the default configuration.

    Use the comparison mode above — if your Config B beats Config A (with defaults)
    by achieving reward > 10 with a higher average, you win!
    """
)

avg_a = st.session_state.get("level3_avg_a", None)
avg_b = st.session_state.get("level3_avg_b", None)
single_avg = st.session_state.get("level3_single_avg", None)

best_non_default = max(filter(None, [avg_b, single_avg]), default=None) if any([avg_b, single_avg]) else None

if best_non_default is not None and best_non_default > 10:
    st.success(f"Challenge complete! Your best config achieved avg reward: {best_non_default:.2f} > 10")
    st.balloons()
    if complete_level(3):
        st.toast("Level 3 complete! +300 XP", icon="🎛️")
elif best_non_default is not None:
    st.warning(
        f"Best non-default avg reward: {best_non_default:.2f}. "
        "Need > 10 to complete the challenge. Keep tuning!"
    )
else:
    st.info("Train configs above to attempt the challenge.")

st.divider()

# ---------------------------------------------------------------------------
# 10. Code Peek — HP Cheat Sheet
# ---------------------------------------------------------------------------
with st.expander("Code Peek: HP Cheat Sheet", expanded=False):
    st.markdown(
        """
| Parameter | What it controls | Too low | Too high | Sweet spot |
|-----------|-----------------|---------|----------|------------|
| **Learning Rate** | Step size for gradient updates | Learns too slowly, may never converge | Unstable, policy collapses | 1e-3 to 3e-2 for most RL tasks |
| **Gamma** | Discount factor = planning horizon | Myopic — only cares about immediate reward | Plans too far ahead, noisy signal | 0.99 for most games (100-step horizon) |
| **GAE Lambda** | Advantage estimation smoothing | High bias — underestimates advantages | High variance — noisy gradient | 0.95 is a solid default |
| **Clip Coef** | Max policy change per update | Too conservative, slow progress | Too aggressive, training instability | 0.1 to 0.2 works almost always |
| **Entropy Coef** | Exploration incentive | Premature convergence to bad policy | Never commits to a strategy | 0.01 for dense rewards, 0.05 for sparse |
| **VF Coef** | Weight of value loss in total loss | Poor value estimates, noisy advantages | Dominates policy learning | 0.5 is standard, rarely needs tuning |

### Rules of thumb

1. **Start with defaults.** Only change one thing at a time.
2. **Learning rate is king.** If nothing works, try halving or doubling it first.
3. **Gamma depends on episode length.** Short episodes (< 100 steps) need lower gamma.
4. **Entropy is your exploration knob.** If the agent gets stuck, increase it.
5. **Clip coef rarely needs changing.** 0.2 works for 90% of environments.
6. **Watch the value loss.** If it explodes, your LR is too high or gamma is wrong.
"""
    )

    st.markdown(
        """
### Common failure modes and fixes

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Reward flatlines at zero | Not exploring enough | Increase `ent_coef` |
| Reward spikes then crashes | Updates too aggressive | Lower LR or tighten `clip_coef` |
| Value loss explodes | LR too high for value network | Reduce LR or increase `vf_coef` |
| Very slow learning | LR too low or gamma wrong | Increase LR; check gamma vs episode length |
| Policy entropy drops to 0 | Collapsed policy | Increase `ent_coef`; check for reward bugs |
"""
    )
