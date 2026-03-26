"""Level 6: Build Your Arena — Custom Environment Design."""

import streamlit as st
import numpy as np
import gymnasium

# Import core.trainer first — it patches signal.signal for Streamlit thread safety
from core.trainer import make_train_config, run_training, get_env_info  # noqa: E402
import pufferlib.emulation  # noqa: E402
from core.renderer import plot_training_curves, plot_reward_distribution
from core.concepts import CONCEPTS
from core.progress import complete_level, record_run, is_level_unlocked
from core.lesson import render_theory

LEVEL = 6
concept = CONCEPTS[LEVEL]


# ---------------------------------------------------------------------------
# Custom Grid World Environment
# ---------------------------------------------------------------------------
class GridWorldEnv(gymnasium.Env):
    """A simple grid world for learning environment design.

    Observation: flattened grid encoding agent position, goal, and obstacles.
        - 0 = empty, 1 = agent, 2 = goal, 3 = obstacle
    Actions: 0=up, 1=down, 2=left, 3=right
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        grid_size=7,
        goal_pos=(6, 6),
        obstacles=None,
        goal_reward=10.0,
        obstacle_penalty=-5.0,
        step_penalty=-0.1,
        max_steps=200,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.goal_pos = goal_pos
        self.obstacles = set(obstacles) if obstacles else set()
        self.goal_reward = goal_reward
        self.obstacle_penalty = obstacle_penalty
        self.step_penalty = step_penalty
        self.max_steps = max_steps

        self.observation_space = gymnasium.spaces.Box(
            low=0, high=3, shape=(grid_size * grid_size,), dtype=np.float32
        )
        self.action_space = gymnasium.spaces.Discrete(4)

        self.agent_pos = None
        self.steps = 0

    def _get_obs(self):
        grid = np.zeros(self.grid_size * self.grid_size, dtype=np.float32)
        # Place goal
        gy, gx = self.goal_pos
        grid[gy * self.grid_size + gx] = 2.0
        # Place obstacles
        for oy, ox in self.obstacles:
            grid[oy * self.grid_size + ox] = 3.0
        # Place agent
        ay, ax = self.agent_pos
        grid[ay * self.grid_size + ax] = 1.0
        return grid

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = (0, 0)
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1
        ay, ax = self.agent_pos

        # Move: 0=up, 1=down, 2=left, 3=right
        if action == 0:
            ay = max(0, ay - 1)
        elif action == 1:
            ay = min(self.grid_size - 1, ay + 1)
        elif action == 2:
            ax = max(0, ax - 1)
        elif action == 3:
            ax = min(self.grid_size - 1, ax + 1)

        self.agent_pos = (ay, ax)

        # Check outcomes
        terminated = False
        reward = self.step_penalty

        if self.agent_pos == self.goal_pos:
            reward = self.goal_reward
            terminated = True
        elif self.agent_pos in self.obstacles:
            reward = self.obstacle_penalty
            terminated = True

        truncated = self.steps >= self.max_steps
        return self._get_obs(), reward, terminated, truncated, {}


# ---------------------------------------------------------------------------
# 1. Header + lock check + skip
# ---------------------------------------------------------------------------
st.title(f"Level {LEVEL}: {concept['title']}")
st.caption("Environment: **Custom Grid World** | XP Reward: 600 | Design and solve your own RL environment")

if not is_level_unlocked(LEVEL):
    st.warning("This level is locked. Complete Level 5 first!")
    if st.button("Skip ahead (unlock anyway)", key="skip_l6"):
        from core.progress import load_progress, save_progress
        data = load_progress()
        for prev in range(1, LEVEL):
            if prev not in data["levels_completed"]:
                data["levels_completed"].append(prev)
        save_progress(data)
        st.rerun()
    st.stop()

st.markdown(
    "Environment design is the most underrated skill in RL. The environment *is* "
    "the specification -- get it wrong and no amount of compute will save you."
)
st.divider()

# ---------------------------------------------------------------------------
# 2. The Game
# ---------------------------------------------------------------------------
with st.expander("About Custom Grid World", expanded=True):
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
# 7. Interactive Experiments — Grid World Builder
# ---------------------------------------------------------------------------
st.header("Interactive Experiments")

st.subheader("Grid World Builder")

st.markdown("""
Design your own grid world environment! Place a goal, add obstacles, and tune
reward values. Then train an RL agent to solve it.
""")

col_grid, col_reward = st.columns([1, 1])

with col_grid:
    st.markdown("**Grid Layout**")

    grid_size = st.slider("Grid Size", min_value=5, max_value=15, value=7, key="grid_size")

    # Goal position
    st.markdown("**Goal Position**")
    goal_col_a, goal_col_b = st.columns(2)
    with goal_col_a:
        goal_row = st.selectbox(
            "Goal Row", list(range(grid_size)), index=min(grid_size - 1, grid_size - 1), key="goal_row"
        )
    with goal_col_b:
        goal_col = st.selectbox(
            "Goal Col", list(range(grid_size)), index=min(grid_size - 1, grid_size - 1), key="goal_col"
        )
    goal_pos = (goal_row, goal_col)

    # Agent start (always top-left for simplicity)
    st.markdown("**Agent Start:** (0, 0) -- top-left corner")

    # Obstacles
    st.markdown("**Obstacles** (select coordinates)")
    num_obstacles = st.slider("Number of Obstacles", 0, 10, 3, key="num_obs")

    obstacles = []
    if num_obstacles > 0:
        obs_cols = st.columns(min(num_obstacles, 3))
        for i in range(num_obstacles):
            col_idx = i % 3
            with obs_cols[col_idx]:
                default_row = min((i + 1) * grid_size // (num_obstacles + 1), grid_size - 1)
                default_col = min((i + 1) * grid_size // (num_obstacles + 2), grid_size - 1)
                o_row = st.selectbox(f"Obs {i+1} Row", list(range(grid_size)), index=default_row, key=f"or_{i}")
                o_col = st.selectbox(f"Obs {i+1} Col", list(range(grid_size)), index=default_col, key=f"oc_{i}")
                pos = (o_row, o_col)
                # Don't allow obstacle on start or goal
                if pos != (0, 0) and pos != goal_pos:
                    obstacles.append(pos)
                elif pos == (0, 0) or pos == goal_pos:
                    st.warning(f"Obstacle {i+1} overlaps start/goal, skipping.")

with col_reward:
    st.markdown("**Reward Design**")

    goal_reward = st.slider(
        "Goal Reward", min_value=1.0, max_value=50.0, value=10.0, step=1.0,
        help="Reward for reaching the goal. Higher = stronger signal.",
        key="goal_rwd",
    )
    obstacle_penalty = st.slider(
        "Obstacle Penalty", min_value=-20.0, max_value=-0.5, value=-5.0, step=0.5,
        help="Penalty for hitting an obstacle. More negative = stronger avoidance.",
        key="obs_pen",
    )
    step_penalty = st.slider(
        "Step Penalty", min_value=-1.0, max_value=0.0, value=-0.1, step=0.05,
        help="Small penalty per step to encourage efficiency. "
             "Too large and the agent gives up; too small and it wanders.",
        key="step_pen",
    )

    # Summary metrics
    st.markdown("---")
    manhattan_dist = abs(goal_row) + abs(goal_col)
    optimal_return = goal_reward + step_penalty * manhattan_dist
    st.metric("Optimal Path Length", manhattan_dist)
    st.metric("Optimal Return (no obstacles)", f"{optimal_return:.1f}")

    max_return_with_penalty = goal_reward + step_penalty * (grid_size * 2)
    st.metric("Worst Efficient Return", f"{max_return_with_penalty:.1f}")

# -- Grid Visualization --
st.subheader("Grid Visualization")

import plotly.graph_objects as go

# Build the grid for visualization
viz_grid = np.zeros((grid_size, grid_size))
viz_grid[goal_pos[0], goal_pos[1]] = 2.0  # Goal
for obs_pos in obstacles:
    viz_grid[obs_pos[0], obs_pos[1]] = 3.0  # Obstacles
viz_grid[0, 0] = 1.0  # Agent start

# Custom text annotations
text_grid = [["" for _ in range(grid_size)] for _ in range(grid_size)]
text_grid[0][0] = "Agent"
text_grid[goal_pos[0]][goal_pos[1]] = "Goal"
for obs_pos in obstacles:
    text_grid[obs_pos[0]][obs_pos[1]] = "X"

# Color mapping: 0=empty(dark), 1=agent(teal), 2=goal(green), 3=obstacle(red)
colorscale = [
    [0.0, "#1a1a2e"],    # empty
    [0.33, "#4ecdc4"],   # agent
    [0.67, "#00d4aa"],   # goal
    [1.0, "#ff6b6b"],    # obstacle
]

fig = go.Figure(data=go.Heatmap(
    z=np.flipud(viz_grid),
    text=list(reversed(text_grid)),
    texttemplate="%{text}",
    textfont={"size": 12, "color": "white"},
    colorscale=colorscale,
    showscale=False,
    zmin=0, zmax=3,
))

fig.update_layout(
    template="plotly_dark",
    height=max(350, grid_size * 40),
    width=max(350, grid_size * 40),
    margin=dict(t=20, b=20, l=20, r=20),
    xaxis=dict(showticklabels=False, showgrid=False, constrain="domain"),
    yaxis=dict(showticklabels=False, showgrid=False, scaleanchor="x"),
)

st.plotly_chart(fig, use_container_width=False)

# -- Code Peek --
st.subheader("Generated Environment Code")

st.markdown("""
Here is the PufferEnv-compatible class that will be used for training.
This is the same `GridWorldEnv` defined above, wrapped with PufferLib's
`GymnasiumPufferEnv` for compatibility with the training pipeline.
""")

code_str = f"""import numpy as np
import gymnasium
import pufferlib.emulation

class GridWorldEnv(gymnasium.Env):
    \"\"\"Custom Grid World — designed in RL Arcade Level 6.\"\"\"

    def __init__(self):
        super().__init__()
        self.grid_size = {grid_size}
        self.goal_pos = {goal_pos}
        self.obstacles = set({obstacles})
        self.goal_reward = {goal_reward}
        self.obstacle_penalty = {obstacle_penalty}
        self.step_penalty = {step_penalty}
        self.max_steps = {grid_size * grid_size * 2}

        self.observation_space = gymnasium.spaces.Box(
            low=0, high=3, shape=({grid_size * grid_size},), dtype=np.float32
        )
        self.action_space = gymnasium.spaces.Discrete(4)
        self.agent_pos = None
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = (0, 0)
        self.steps = 0
        return self._get_obs(), {{}}

    def _get_obs(self):
        grid = np.zeros({grid_size * grid_size}, dtype=np.float32)
        gy, gx = self.goal_pos
        grid[gy * {grid_size} + gx] = 2.0
        for oy, ox in self.obstacles:
            grid[oy * {grid_size} + ox] = 3.0
        ay, ax = self.agent_pos
        grid[ay * {grid_size} + ax] = 1.0
        return grid

    def step(self, action):
        self.steps += 1
        ay, ax = self.agent_pos
        if action == 0: ay = max(0, ay - 1)         # up
        elif action == 1: ay = min({grid_size - 1}, ay + 1)  # down
        elif action == 2: ax = max(0, ax - 1)        # left
        elif action == 3: ax = min({grid_size - 1}, ax + 1)  # right
        self.agent_pos = (ay, ax)

        reward = self.step_penalty
        terminated = False
        if self.agent_pos == self.goal_pos:
            reward = self.goal_reward
            terminated = True
        elif self.agent_pos in self.obstacles:
            reward = self.obstacle_penalty
            terminated = True

        truncated = self.steps >= self.max_steps
        return self._get_obs(), reward, terminated, truncated, {{}}

# Wrap for PufferLib compatibility
env = pufferlib.emulation.GymnasiumPufferEnv(env_creator=GridWorldEnv)
"""

st.code(code_str, language="python")

# -- Training --
st.subheader("Train Your Custom Environment")

st.markdown("""
Train a PPO agent on your custom grid world. The environment is wrapped with
PufferLib's `GymnasiumPufferEnv` to make it compatible with the training pipeline.
""")

total_timesteps = st.select_slider(
    "Training timesteps",
    options=[25_000, 50_000, 100_000, 200_000],
    value=50_000,
    key="gridworld_steps",
)

if st.button("Train on Custom Grid World", type="primary", key="train_gridworld"):
    progress_bar = st.progress(0, text="Initializing custom environment...")
    chart_placeholder = st.empty()

    try:
        # Create the environment with user-specified parameters
        max_steps = grid_size * grid_size * 2

        def env_creator_fn(**kwargs):
            env = GridWorldEnv(
                grid_size=grid_size,
                goal_pos=goal_pos,
                obstacles=obstacles,
                goal_reward=goal_reward,
                obstacle_penalty=obstacle_penalty,
                step_penalty=step_penalty,
                max_steps=max_steps,
            )
            return pufferlib.emulation.GymnasiumPufferEnv(env_creator=lambda **kw: env)

        # Manual training loop for custom env
        import time
        import torch
        from core.trainer import TrainMetrics
        from pufferlib import pufferl

        metrics = TrainMetrics()
        start_time = time.time()

        # Build config from a base and override
        args = pufferl.load_config("puffer_cartpole")  # Base config for structure
        from core.trainer import get_device
        args["train"]["device"] = get_device()
        args["train"]["total_timesteps"] = total_timesteps
        args["train"]["compile"] = False
        # Custom env has 1 agent, so batch_size = 1 * bptt_horizon = 16
        # minibatch_size must be <= batch_size
        args["train"]["bptt_horizon"] = 16
        args["train"]["minibatch_size"] = 16
        args["train"]["max_minibatch_size"] = 16
        args["train"]["batch_size"] = "auto"
        args["vec"]["num_envs"] = 1
        args["vec"]["backend"] = "Serial"
        args["env"]["num_envs"] = 1  # Single custom env

        # Create vectorized env directly
        import pufferlib.vector
        vecenv = pufferlib.vector.make(
            env_creator_fn,
            num_envs=args["vec"]["num_envs"],
            backend=pufferlib.vector.Serial,
        )
        policy = pufferl.load_policy(args, vecenv)

        train_config = dict(**args["train"], env="custom_gridworld")
        trainer = pufferl.PuffeRL(train_config, vecenv, policy)
        trainer.print_dashboard = lambda: None  # Suppress terminal output

        epoch = 0
        while trainer.global_step < total_timesteps:
            stats = trainer.evaluate()
            logs = trainer.train()
            epoch += 1
            metrics.global_steps.append(trainer.global_step)

            if logs:
                metrics.epoch_rewards.append(logs.get("environment/score", logs.get("environment/episode_return", 0)))
                metrics.epoch_lengths.append(logs.get("environment/episode_length", 0))
                metrics.epoch_policy_loss.append(logs.get("losses/policy_loss", 0))
                metrics.epoch_value_loss.append(logs.get("losses/value_loss", 0))
                metrics.epoch_entropy.append(logs.get("losses/entropy", 0))
                metrics.epoch_sps.append(logs.get("SPS", 0))

            # Update progress
            pct = min(trainer.global_step / total_timesteps, 1.0)
            progress_bar.progress(pct, text=f"Epoch {epoch} | Step {trainer.global_step:,}/{total_timesteps:,}")

            if len(metrics.epoch_rewards) >= 2:
                chart_placeholder.plotly_chart(
                    plot_training_curves(metrics, title="Custom Grid World Training"),
                    use_container_width=True,
                )

        metrics.total_time = time.time() - start_time
        trainer.close()

        progress_bar.progress(1.0, text="Training complete!")

        final_return = metrics.epoch_rewards[-1] if metrics.epoch_rewards else 0.0
        st.success(
            f"Training complete in {metrics.total_time:.1f}s | "
            f"Final avg return: {final_return:.2f}"
        )

        # Record the run
        record_run(
            level=LEVEL,
            game="Custom GridWorld",
            config={
                "grid_size": grid_size,
                "goal_pos": list(goal_pos),
                "num_obstacles": len(obstacles),
                "goal_reward": goal_reward,
                "obstacle_penalty": obstacle_penalty,
                "step_penalty": step_penalty,
                "total_timesteps": total_timesteps,
            },
            metrics={"final_return": final_return, "total_time": metrics.total_time},
            duration_s=metrics.total_time,
        )

        # Show reward distribution
        if metrics.epoch_rewards:
            st.plotly_chart(
                plot_reward_distribution(
                    metrics.epoch_rewards,
                    title="Custom Grid World Return Distribution",
                ),
                use_container_width=True,
            )

        # Check if agent solved it (reached goal)
        if metrics.epoch_rewards and final_return > 0:
            st.success("The agent is reaching the goal! Positive returns indicate successful navigation.")
        elif metrics.epoch_rewards:
            st.info(
                "The agent hasn't consistently reached the goal yet. "
                "Try more timesteps, a larger goal reward, or fewer obstacles."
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
st.header("Challenge: Design and Solve a Grid World")

st.markdown("""
Design a grid world where the agent successfully learns to reach the goal
(positive average return by end of training).

**Tips:**
- Start simple: small grid, few obstacles, high goal reward.
- The step penalty should be small enough that the agent doesn't "give up."
- Manhattan distance from (0,0) to goal is the minimum path length.
- If training stalls, increase timesteps or simplify the layout.
""")

if st.button("Complete Level 6", key="complete_l6"):
    from core.progress import load_progress
    data = load_progress()
    runs = [r for r in data.get("runs", []) if r.get("level") == LEVEL]
    if runs:
        best_return = max(r.get("metrics", {}).get("final_return", 0) for r in runs)
        if best_return > 0:
            complete_level(LEVEL)
            st.success(
                f"Level 6 Complete! Best return: {best_return:.1f}. "
                "Env Architect unlocked! You've completed RL Arcade!"
            )
            st.balloons()
        else:
            st.warning(
                f"Not quite -- best return so far is {best_return:.1f}. "
                "The agent needs to reach the goal (positive return). "
                "Try adjusting your environment design."
            )
    else:
        st.warning("Run at least one training session first!")
