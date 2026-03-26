"""Simple matplotlib/plotly-based visualizations for RL environments.

Since PufferLib's Ocean games use raylib for rendering (native window, can't capture frames),
we create schematic visualizations from observation data instead.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_training_curves(metrics, title="Training Progress"):
    """Plot reward and loss curves from training metrics."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Episode Return", "Episode Length", "Policy Loss", "Value Loss"),
        vertical_spacing=0.12,
        horizontal_spacing=0.1,
    )

    steps = metrics.global_steps or list(range(len(metrics.epoch_rewards)))

    if metrics.epoch_rewards:
        n = len(metrics.epoch_rewards)
        fig.add_trace(go.Scatter(
            x=steps[:n], y=metrics.epoch_rewards,
            mode="lines", name="Return",
            line=dict(color="#00d4aa", width=2),
        ), row=1, col=1)

    if metrics.epoch_lengths:
        n = len(metrics.epoch_lengths)
        fig.add_trace(go.Scatter(
            x=steps[:n], y=metrics.epoch_lengths,
            mode="lines", name="Length",
            line=dict(color="#4ecdc4", width=2),
        ), row=1, col=2)

    if metrics.epoch_policy_loss:
        n = len(metrics.epoch_policy_loss)
        fig.add_trace(go.Scatter(
            x=steps[:n], y=metrics.epoch_policy_loss,
            mode="lines", name="Policy Loss",
            line=dict(color="#ff6b6b", width=2),
        ), row=2, col=1)

    if metrics.epoch_value_loss:
        n = len(metrics.epoch_value_loss)
        fig.add_trace(go.Scatter(
            x=steps[:n], y=metrics.epoch_value_loss,
            mode="lines", name="Value Loss",
            line=dict(color="#ffa94d", width=2),
        ), row=2, col=2)

    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=500,
        showlegend=False,
        margin=dict(t=60, b=40, l=50, r=30),
    )

    for i in range(1, 3):
        for j in range(1, 3):
            fig.update_xaxes(title_text="Steps", row=i, col=j)

    return fig


def plot_cartpole_state(obs):
    """Visualize a CartPole state: [x, x_dot, theta, theta_dot]."""
    obs = np.array(obs).flatten()[:4]
    x, _, theta, _ = obs

    cart_w, cart_h = 0.4, 0.2
    pole_len = 0.6

    pole_x = x + pole_len * np.sin(theta)
    pole_y = cart_h / 2 + pole_len * np.cos(theta)

    fig = go.Figure()

    # Track
    fig.add_shape(type="line", x0=-2.4, y0=0, x1=2.4, y1=0,
                  line=dict(color="#555", width=2))

    # Cart
    fig.add_shape(type="rect",
                  x0=x - cart_w / 2, y0=0,
                  x1=x + cart_w / 2, y1=cart_h,
                  fillcolor="#4ecdc4", line=dict(color="#2c3e50", width=2))

    # Pole
    fig.add_trace(go.Scatter(
        x=[x, pole_x], y=[cart_h / 2, pole_y],
        mode="lines", line=dict(color="#ff6b6b", width=6),
        showlegend=False,
    ))

    # Pole tip
    fig.add_trace(go.Scatter(
        x=[pole_x], y=[pole_y],
        mode="markers", marker=dict(color="#ff6b6b", size=12),
        showlegend=False,
    ))

    fig.update_layout(
        template="plotly_dark",
        xaxis=dict(range=[-2.5, 2.5], showgrid=False, zeroline=False),
        yaxis=dict(range=[-0.2, 1.2], showgrid=False, zeroline=False, scaleanchor="x"),
        height=300,
        margin=dict(t=20, b=20, l=20, r=20),
    )
    return fig


def plot_snake_grid(obs):
    """Visualize Snake observation grid (11x11 int8 array)."""
    obs = np.array(obs)
    if obs.ndim == 1:
        side = int(np.sqrt(obs.shape[0]))
        obs = obs.reshape(side, side)
    elif obs.ndim > 2:
        obs = obs[0]  # Take first agent

    # 0=empty, 1=food, 2=snake body
    colorscale = [[0, "#1a1a2e"], [0.5, "#e94560"], [1.0, "#0f3460"]]

    fig = go.Figure(data=go.Heatmap(
        z=np.flipud(obs),
        colorscale=colorscale,
        showscale=False,
        zmin=0, zmax=2,
    ))
    fig.update_layout(
        template="plotly_dark",
        height=350, width=350,
        margin=dict(t=20, b=20, l=20, r=20),
        xaxis=dict(showticklabels=False, showgrid=False),
        yaxis=dict(showticklabels=False, showgrid=False),
    )
    return fig


def plot_reward_distribution(rewards, title="Reward Distribution"):
    """Histogram of episode rewards."""
    fig = go.Figure(data=go.Histogram(
        x=rewards,
        nbinsx=30,
        marker_color="#00d4aa",
    ))
    fig.update_layout(
        title=title,
        template="plotly_dark",
        xaxis_title="Total Episode Reward",
        yaxis_title="Count",
        height=300,
        margin=dict(t=40, b=40, l=50, r=30),
    )
    return fig


def plot_comparison(metrics_a, metrics_b, label_a="Config A", label_b="Config B"):
    """Compare two training runs side by side."""
    fig = go.Figure()

    if metrics_a.epoch_rewards:
        fig.add_trace(go.Scatter(
            y=metrics_a.epoch_rewards,
            mode="lines", name=label_a,
            line=dict(color="#00d4aa", width=2),
        ))
    if metrics_b.epoch_rewards:
        fig.add_trace(go.Scatter(
            y=metrics_b.epoch_rewards,
            mode="lines", name=label_b,
            line=dict(color="#ff6b6b", width=2),
        ))

    fig.update_layout(
        title="Reward Comparison",
        template="plotly_dark",
        xaxis_title="Epoch",
        yaxis_title="Episode Return",
        height=400,
        margin=dict(t=40, b=40, l=50, r=30),
    )
    return fig


# ---------------------------------------------------------------------------
# Concept Visualizations — interactive educational diagrams
# ---------------------------------------------------------------------------

# Shared color palette
_GREEN = "#00d4aa"
_RED = "#ff6b6b"
_ORANGE = "#ffa94d"
_PURPLE = "#7b2ff7"
_TEAL = "#4ecdc4"
_LIGHT_PURPLE = "#b388ff"

_PALETTE = [_GREEN, _RED, _ORANGE, _PURPLE, _TEAL, _LIGHT_PURPLE]


def viz_rl_loop():
    """Circular flow diagram: Agent → Action → Environment → State,Reward → Agent."""
    fig = go.Figure()

    # Node positions around a circle (top, right, bottom, left)
    labels = ["Agent", "Action", "Environment", "State &\nReward"]
    colors = [_PURPLE, _ORANGE, _TEAL, _GREEN]
    # Angles: top=90, right=0, bottom=270, left=180 (degrees)
    angles_deg = [90, 0, 270, 180]
    radius = 1.0
    xs = [radius * np.cos(np.radians(a)) for a in angles_deg]
    ys = [radius * np.sin(np.radians(a)) for a in angles_deg]

    # Draw nodes
    fig.add_trace(go.Scatter(
        x=xs, y=ys,
        mode="markers+text",
        marker=dict(size=60, color=colors, line=dict(width=2, color="white")),
        text=labels,
        textposition="middle center",
        textfont=dict(size=11, color="white", family="Arial Black"),
        hoverinfo="text",
        hovertext=[
            "The agent observes and decides",
            "Action sent to the environment",
            "Environment transitions to new state",
            "Feedback: new state + reward signal",
        ],
        showlegend=False,
    ))

    # Draw arrows between consecutive nodes
    arrow_color = "rgba(255,255,255,0.6)"
    for i in range(len(labels)):
        j = (i + 1) % len(labels)
        # Arrow from node i to node j
        fig.add_annotation(
            x=xs[j], y=ys[j],
            ax=xs[i], ay=ys[i],
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=3, arrowsize=1.5, arrowwidth=2,
            arrowcolor=arrow_color,
        )

    fig.update_layout(
        title=dict(text="The RL Loop", font=dict(size=16)),
        template="plotly_dark",
        height=320,
        xaxis=dict(range=[-1.8, 1.8], showgrid=False, zeroline=False,
                   showticklabels=False),
        yaxis=dict(range=[-1.6, 1.6], showgrid=False, zeroline=False,
                   showticklabels=False, scaleanchor="x"),
        margin=dict(t=50, b=20, l=20, r=20),
    )
    return fig


def viz_discount_factor(gammas=None):
    """Show how γ controls the effective planning horizon.

    X-axis = timestep (0-200), Y-axis = γ^t (weight of future reward).
    """
    if gammas is None:
        gammas = [0.9, 0.95, 0.99, 0.999]

    t = np.arange(0, 201)
    fig = go.Figure()

    colors = [_GREEN, _ORANGE, _PURPLE, _TEAL]
    for i, g in enumerate(gammas):
        weights = g ** t
        horizon = 1.0 / (1.0 - g) if g < 1.0 else float("inf")
        label = f"γ={g}  (horizon≈{horizon:.0f})"
        fig.add_trace(go.Scatter(
            x=t, y=weights,
            mode="lines", name=label,
            line=dict(color=colors[i % len(colors)], width=2),
        ))
        # Annotate effective horizon line
        if horizon <= 200:
            fig.add_vline(
                x=horizon, line_dash="dot",
                line_color=colors[i % len(colors)],
                opacity=0.5,
            )

    fig.update_layout(
        title=dict(text="Discount Factor — Future Reward Weight γ<sup>t</sup>",
                   font=dict(size=14)),
        template="plotly_dark",
        xaxis_title="Timestep t",
        yaxis_title="γ<sup>t</sup> (reward weight)",
        height=320,
        margin=dict(t=50, b=50, l=60, r=30),
        legend=dict(x=0.55, y=0.95, bgcolor="rgba(0,0,0,0.4)"),
    )
    return fig


def viz_bellman_backup():
    """Tree diagram showing one-step Bellman backup V(s) = max[R + γ·V(s')]."""
    fig = go.Figure()

    # Tree layout: root s, two children (a1, a2), each with reward+next-state
    # Level 0 — state s
    nodes_x = [0.0]
    nodes_y = [3.0]
    node_labels = ["s"]
    node_colors = [_PURPLE]

    # Level 1 — actions
    nodes_x += [-1.0, 1.0]
    nodes_y += [2.0, 2.0]
    node_labels += ["a₁", "a₂"]
    node_colors += [_ORANGE, _ORANGE]

    # Level 2 — (reward, next state)
    nodes_x += [-1.0, 1.0]
    nodes_y += [1.0, 1.0]
    node_labels += ["R₁ + γ·V(s₁')", "R₂ + γ·V(s₂')"]
    node_colors += [_GREEN, _GREEN]

    # Edges
    edges_x = []
    edges_y = []
    connections = [(0, 1), (0, 2), (1, 3), (2, 4)]
    for a, b in connections:
        edges_x += [nodes_x[a], nodes_x[b], None]
        edges_y += [nodes_y[a], nodes_y[b], None]

    fig.add_trace(go.Scatter(
        x=edges_x, y=edges_y,
        mode="lines",
        line=dict(color="rgba(255,255,255,0.4)", width=2),
        hoverinfo="skip",
        showlegend=False,
    ))

    fig.add_trace(go.Scatter(
        x=nodes_x, y=nodes_y,
        mode="markers+text",
        marker=dict(size=[50, 40, 40, 30, 30], color=node_colors,
                    line=dict(width=2, color="white")),
        text=node_labels,
        textposition=["top center", "middle left", "middle right",
                      "bottom center", "bottom center"],
        textfont=dict(size=12, color="white"),
        hoverinfo="skip",
        showlegend=False,
    ))

    # Bellman equation annotation at root
    fig.add_annotation(
        x=0.0, y=3.55,
        text="<b>V(s) = max<sub>a</sub> [ R(s,a) + γ · V(s') ]</b>",
        showarrow=False,
        font=dict(size=13, color=_GREEN),
    )

    fig.update_layout(
        title=dict(text="Bellman Backup (One-Step Lookahead)", font=dict(size=14)),
        template="plotly_dark",
        height=320,
        xaxis=dict(range=[-2.2, 2.2], showgrid=False, zeroline=False,
                   showticklabels=False),
        yaxis=dict(range=[0.3, 4.0], showgrid=False, zeroline=False,
                   showticklabels=False),
        margin=dict(t=50, b=20, l=20, r=20),
    )
    return fig


def viz_ppo_clipping(epsilon=0.2):
    """Visualise the PPO clipped surrogate objective.

    Shows unclipped objective, clipping bounds, and the effective min().
    """
    ratio = np.linspace(0.0, 3.0, 500)
    # Assume positive advantage for illustration (A > 0 case)
    A_pos = 1.0  # normalised

    unclipped = ratio * A_pos
    clipped_ratio = np.clip(ratio, 1.0 - epsilon, 1.0 + epsilon)
    clipped_obj = clipped_ratio * A_pos
    effective = np.minimum(unclipped, clipped_obj)

    fig = go.Figure()

    # Shaded clipping region
    fig.add_vrect(
        x0=1.0 - epsilon, x1=1.0 + epsilon,
        fillcolor=_PURPLE, opacity=0.12,
        line_width=0,
        annotation_text="clip region", annotation_position="top",
        annotation_font=dict(color=_LIGHT_PURPLE, size=10),
    )

    fig.add_trace(go.Scatter(
        x=ratio, y=unclipped,
        mode="lines", name="Unclipped r(θ)·A",
        line=dict(color=_ORANGE, width=2, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=ratio, y=clipped_obj,
        mode="lines", name=f"Clipped (ε={epsilon})",
        line=dict(color=_LIGHT_PURPLE, width=2, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=ratio, y=effective,
        mode="lines", name="PPO objective min()",
        line=dict(color=_GREEN, width=3),
    ))

    fig.add_annotation(
        x=2.5, y=1.2 * A_pos,
        text="Prevents too-large<br>policy updates",
        showarrow=True, arrowhead=2,
        ax=-40, ay=-30,
        font=dict(color="white", size=10),
        arrowcolor="white",
    )

    fig.update_layout(
        title=dict(text=f"PPO Clipped Objective (ε={epsilon}, A>0)",
                   font=dict(size=14)),
        template="plotly_dark",
        xaxis_title="Probability ratio  π(a|s) / π_old(a|s)",
        yaxis_title="Objective",
        height=320,
        margin=dict(t=50, b=50, l=60, r=30),
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.4)"),
    )
    return fig


def viz_advantage():
    """Positive vs negative advantage intuition — bar chart pair."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Positive Advantage (A > 0)",
            "Negative Advantage (A < 0)",
        ),
        horizontal_spacing=0.15,
    )

    actions = ["jump", "duck", "wait"]

    # Positive advantage: action was better than average
    pos_values = [0.8, 0.3, 0.1]
    fig.add_trace(go.Bar(
        x=actions, y=pos_values,
        marker_color=_GREEN,
        text=["+80%", "+30%", "+10%"],
        textposition="outside",
        textfont=dict(color=_GREEN),
        showlegend=False,
    ), row=1, col=1)

    # Negative advantage: action was worse than average
    neg_values = [-0.6, -0.2, -0.9]
    fig.add_trace(go.Bar(
        x=actions, y=neg_values,
        marker_color=_RED,
        text=["-60%", "-20%", "-90%"],
        textposition="outside",
        textfont=dict(color=_RED),
        showlegend=False,
    ), row=1, col=2)

    fig.add_annotation(
        x=0.22, y=-0.18, xref="paper", yref="paper",
        text="↑ Increase probability",
        showarrow=False, font=dict(color=_GREEN, size=11),
    )
    fig.add_annotation(
        x=0.78, y=-0.18, xref="paper", yref="paper",
        text="↓ Decrease probability",
        showarrow=False, font=dict(color=_RED, size=11),
    )

    fig.update_layout(
        title=dict(text="Advantage — Was This Action Better or Worse Than Average?",
                   font=dict(size=14)),
        template="plotly_dark",
        height=300,
        margin=dict(t=60, b=60, l=40, r=40),
    )
    fig.update_yaxes(title_text="Advantage", row=1, col=1)
    fig.update_yaxes(title_text="Advantage", row=1, col=2)
    return fig


def viz_gae_lambda(lambdas=None):
    """Bias-variance tradeoff: exponentially decaying TD-error weights for GAE(λ)."""
    if lambdas is None:
        lambdas = [0.0, 0.5, 0.9, 1.0]

    t = np.arange(0, 21)
    fig = go.Figure()

    colors = [_RED, _ORANGE, _TEAL, _PURPLE]
    annotations_map = {
        0.0: "TD(0) — low variance, high bias",
        1.0: "MC — high variance, low bias",
    }

    for i, lam in enumerate(lambdas):
        weights = (lam ** t) * (1 - lam) if lam < 1.0 else np.ones_like(t, dtype=float) / len(t)
        # For λ=1.0, all steps weighted equally (Monte Carlo)
        if lam == 1.0:
            weights = np.ones_like(t, dtype=float)
            weights = weights / weights.sum()  # normalise for visualisation
        elif lam == 0.0:
            weights = np.zeros_like(t, dtype=float)
            weights[0] = 1.0
        else:
            weights = (1 - lam) * (lam ** t)

        label = f"λ={lam}"
        if lam in annotations_map:
            label += f"  ({annotations_map[lam]})"

        fig.add_trace(go.Scatter(
            x=t, y=weights,
            mode="lines+markers", name=label,
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(size=4),
        ))

    fig.update_layout(
        title=dict(text="GAE(λ) — Weight on Each Timestep's TD Error",
                   font=dict(size=14)),
        template="plotly_dark",
        xaxis_title="Timestep offset k",
        yaxis_title="Weight on δ<sub>t+k</sub>",
        height=320,
        margin=dict(t=50, b=50, l=60, r=30),
        legend=dict(x=0.45, y=0.95, bgcolor="rgba(0,0,0,0.4)"),
    )
    return fig


def viz_reward_landscape():
    """Sparse vs dense reward comparison — two subplots."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Sparse Reward", "Dense Reward"),
        horizontal_spacing=0.12,
    )

    t = np.arange(0, 101)

    # Sparse reward: zero everywhere except at goal (step 100)
    sparse = np.zeros_like(t, dtype=float)
    sparse[-1] = 1.0
    fig.add_trace(go.Scatter(
        x=t, y=sparse,
        mode="lines", line=dict(color=_RED, width=2),
        showlegend=False,
    ), row=1, col=1)
    fig.add_annotation(
        x=100, y=1.05, xref="x1", yref="y1",
        text="Goal reached!",
        showarrow=True, arrowhead=2, ax=-40, ay=-25,
        font=dict(color=_RED, size=10), arrowcolor=_RED,
    )
    fig.add_annotation(
        x=50, y=-0.25, xref="x1", yref="y1",
        text="Hard to learn but honest signal",
        showarrow=False, font=dict(color="rgba(255,255,255,0.6)", size=9),
    )

    # Dense reward: gradual increase toward goal
    dense = 1.0 / (1.0 + np.exp(-0.1 * (t - 50)))  # sigmoid shape
    fig.add_trace(go.Scatter(
        x=t, y=dense,
        mode="lines", line=dict(color=_GREEN, width=2),
        showlegend=False,
    ), row=1, col=2)
    fig.add_annotation(
        x=50, y=-0.25, xref="x2", yref="y2",
        text="Easy to hack but fast to learn",
        showarrow=False, font=dict(color="rgba(255,255,255,0.6)", size=9),
    )

    fig.update_layout(
        title=dict(text="Reward Landscape — Sparse vs Dense", font=dict(size=14)),
        template="plotly_dark",
        height=280,
        margin=dict(t=60, b=60, l=50, r=30),
    )
    fig.update_xaxes(title_text="Timestep", row=1, col=1)
    fig.update_xaxes(title_text="Timestep", row=1, col=2)
    fig.update_yaxes(title_text="Reward", row=1, col=1)
    fig.update_yaxes(title_text="Reward", row=1, col=2)
    return fig


def viz_exploration_exploitation():
    """Exploration-exploitation tradeoff over training progress."""
    t = np.linspace(0, 100, 300)

    # Exploitation-only: converges fast but to a suboptimal solution
    exploit_only = 0.6 * (1 - np.exp(-0.05 * t))

    # Explore-then-exploit: slow start, discovers better solution
    explore_phase = 0.2 * (1 - np.exp(-0.03 * t))
    exploit_phase = 0.95 * (1 - np.exp(-0.04 * np.maximum(t - 40, 0)))
    explore_then_exploit = np.where(t < 40, explore_phase, exploit_phase)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=t, y=exploit_only,
        mode="lines", name="Exploit only (greedy)",
        line=dict(color=_RED, width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=t, y=explore_then_exploit,
        mode="lines", name="Explore → exploit",
        line=dict(color=_GREEN, width=2.5),
    ))

    # Shade exploration phase
    fig.add_vrect(
        x0=0, x1=40,
        fillcolor=_PURPLE, opacity=0.08,
        line_width=0,
    )
    fig.add_annotation(
        x=20, y=0.05, text="exploration phase",
        showarrow=False, font=dict(color=_LIGHT_PURPLE, size=10),
    )

    fig.add_annotation(
        x=85, y=0.62,
        text="Plateau — stuck at<br>suboptimal policy",
        showarrow=True, arrowhead=2, ax=0, ay=-35,
        font=dict(color=_RED, size=10), arrowcolor=_RED,
    )
    fig.add_annotation(
        x=85, y=0.92,
        text="Better solution<br>discovered!",
        showarrow=True, arrowhead=2, ax=0, ay=30,
        font=dict(color=_GREEN, size=10), arrowcolor=_GREEN,
    )

    fig.update_layout(
        title=dict(text="Exploration vs Exploitation", font=dict(size=14)),
        template="plotly_dark",
        xaxis_title="Training Progress",
        yaxis_title="Cumulative Reward",
        height=300,
        margin=dict(t=50, b=50, l=60, r=30),
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.4)"),
    )
    return fig


def viz_multi_agent_spectrum():
    """Horizontal spectrum: Cooperative ↔ Mixed ↔ Competitive with examples."""
    fig = go.Figure()

    # Three colored regions
    regions = [
        (0, 1, _GREEN, "Fully Cooperative", 0.12),
        (1, 2, _ORANGE, "Mixed Motive", 0.12),
        (2, 3, _RED, "Fully Competitive", 0.12),
    ]
    for x0, x1, color, label, opacity in regions:
        fig.add_shape(
            type="rect", x0=x0, x1=x1, y0=0, y1=1,
            fillcolor=color, opacity=opacity,
            line=dict(width=0),
        )
        fig.add_annotation(
            x=(x0 + x1) / 2, y=0.85,
            text=f"<b>{label}</b>",
            showarrow=False,
            font=dict(color=color, size=13),
        )

    # Example placements
    examples = [
        (0.3, 0.45, "Robot Swarm", _GREEN),
        (0.7, 0.45, "Self-Driving\nConvoy", _GREEN),
        (1.3, 0.45, "Snake\n(multi-agent)", _ORANGE),
        (1.7, 0.45, "Economy /\nTrading", _ORANGE),
        (2.3, 0.45, "Go / Chess", _RED),
        (2.7, 0.45, "StarCraft", _RED),
    ]
    ex_x = [e[0] for e in examples]
    ex_y = [e[1] for e in examples]
    ex_text = [e[2] for e in examples]
    ex_color = [e[3] for e in examples]

    fig.add_trace(go.Scatter(
        x=ex_x, y=ex_y,
        mode="markers+text",
        marker=dict(size=30, color=ex_color, opacity=0.7,
                    line=dict(width=1, color="white")),
        text=ex_text,
        textposition="bottom center",
        textfont=dict(size=9, color="white"),
        hoverinfo="text",
        showlegend=False,
    ))

    # Gradient arrow at bottom
    fig.add_annotation(
        x=0.05, y=0.1, ax=2.95, ay=0.1,
        xref="x", yref="y", axref="x", ayref="y",
        showarrow=True, arrowhead=3, arrowsize=1.5,
        arrowwidth=2, arrowcolor="white",
        text="", opacity=0.4,
    )

    fig.update_layout(
        title=dict(text="Multi-Agent Spectrum", font=dict(size=14)),
        template="plotly_dark",
        height=260,
        xaxis=dict(range=[-0.1, 3.1], showgrid=False, zeroline=False,
                   showticklabels=False),
        yaxis=dict(range=[-0.05, 1.05], showgrid=False, zeroline=False,
                   showticklabels=False),
        margin=dict(t=50, b=20, l=20, r=20),
    )
    return fig


def viz_mdp_design_checklist():
    """Radar chart — 5 dimensions of MDP design with two profiles."""
    categories = [
        "Observation\nRichness",
        "Action\nGranularity",
        "Reward\nDensity",
        "Episode\nLength",
        "Complexity",
    ]

    # Close the polygon by repeating first value
    too_simple = [1, 1, 1, 1, 1, 1]
    good_design = [4, 3, 4, 3, 3, 4]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=too_simple,
        theta=categories + [categories[0]],
        fill="toself",
        name="Too Simple",
        fillcolor="rgba(255,107,107,0.15)",
        line=dict(color=_RED, width=2),
    ))
    fig.add_trace(go.Scatterpolar(
        r=good_design,
        theta=categories + [categories[0]],
        fill="toself",
        name="Good Design",
        fillcolor="rgba(0,212,170,0.15)",
        line=dict(color=_GREEN, width=2),
    ))

    fig.update_layout(
        title=dict(text="MDP Design Checklist", font=dict(size=14)),
        template="plotly_dark",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 5], showticklabels=False,
                            gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.15)"),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=350,
        margin=dict(t=60, b=40, l=60, r=60),
        legend=dict(x=0.82, y=1.0, bgcolor="rgba(0,0,0,0.4)"),
    )
    return fig


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

CONCEPT_VISUALS = {
    "rl_loop": viz_rl_loop,
    "discount_factor": viz_discount_factor,
    "bellman_backup": viz_bellman_backup,
    "ppo_clipping": viz_ppo_clipping,
    "advantage": viz_advantage,
    "gae_lambda": viz_gae_lambda,
    "reward_landscape": viz_reward_landscape,
    "exploration_exploitation": viz_exploration_exploitation,
    "multi_agent_spectrum": viz_multi_agent_spectrum,
    "mdp_design_checklist": viz_mdp_design_checklist,
}


def get_concept_visual(key, **kwargs):
    """Look up and call a concept visualization by key. Extra kwargs are forwarded."""
    return CONCEPT_VISUALS[key](**kwargs)
