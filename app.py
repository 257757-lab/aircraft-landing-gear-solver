import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# =========================================================
# AIRCRAFT LANDING GEAR SOLVER
# Statics Engineering Project
# =========================================================

st.set_page_config(
    page_title="Aircraft Landing Gear Solver",
    page_icon="✈️",
    layout="wide"
)

# ---------------------- DESIGN ---------------------------

st.markdown("""
<style>
    .main {
        background-color: #f7f8fa;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(120deg, #102b46, #1d5271);
        padding: 30px;
        border-radius: 15px;
        color: white;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 8px;
    }

    .hero p {
        color: #e3edf5;
        font-size: 16px;
    }

    .section-card {
        background: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e3e8ee;
        margin-bottom: 15px;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e3e8ee;
        padding: 15px;
        border-radius: 10px;
    }

    .small-note {
        color: #64748b;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------- FUNCTIONS ------------------------

def calculate_equilibrium(weight, xg, yg, support_positions):
    """
    Vertical reaction equilibrium model.

    Sum R = W
    Sum xR = W*xg
    Sum yR = W*yg
    """

    A = np.array([
        [1.0 for _ in support_positions],
        [p[0] for p in support_positions],
        [p[1] for p in support_positions]
    ], dtype=float)

    b = np.array([
        weight,
        weight * xg,
        weight * yg
    ], dtype=float)

    rank_A = np.linalg.matrix_rank(A)
    augmented = np.column_stack((A, b))
    rank_augmented = np.linalg.matrix_rank(augmented)

    return A, b, rank_A, rank_augmented


def draw_plan_view(support_positions, xg, yg, weight, reactions=None):
    fig, ax = plt.subplots(figsize=(9, 5))

    xs = [p[0] for p in support_positions]
    ys = [p[1] for p in support_positions]

    ax.scatter(
        xs, ys,
        s=180,
        marker="s",
        label="Landing gear supports",
        zorder=3
    )

    for i, (x, y) in enumerate(support_positions):
        ax.annotate(
            f"Support {i + 1}",
            (x, y),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=9
        )

        if reactions is not None:
            ax.annotate(
                f"R{i + 1} = {reactions[i]:.2f} N",
                (x, y),
                xytext=(8, -18),
                textcoords="offset points",
                fontsize=8
            )

    ax.scatter(
        [xg], [yg],
        color="red",
        marker="*",
        s=260,
        label="Center of gravity",
        zorder=4
    )

    ax.annotate(
        "CG",
        (xg, yg),
        xytext=(10, 10),
        textcoords="offset points",
        color="red",
        fontweight="bold"
    )

    ax.set_title("Aircraft Landing Gear - Top View")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.axis("equal")
    ax.legend()

    ax.text(
        0.02, 0.02,
        f"Aircraft weight: {weight:.2f} N\n"
        "Vertical forces act perpendicular to this plan view.",
        transform=ax.transAxes,
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.8)
    )

    fig.tight_layout()
    return fig


def draw_side_view(weight, a, b, xg):
    fig, ax = plt.subplots(figsize=(12, 6))

    ground_y = 0.35
    body_y = 2.0

    # Ground line
    ax.plot(
        [-1, b + 1],
        [ground_y, ground_y],
        color="black",
        linewidth=2
    )

    # Aircraft body
    ax.plot(
        [-0.5, b + 0.5],
        [body_y, body_y],
        color="#24577a",
        linewidth=7,
        solid_capstyle="round"
    )

    # Aircraft nose and tail
    ax.plot(
        [-0.5, 0],
        [body_y, body_y + 0.2],
        color="#24577a",
        linewidth=3
    )

    ax.plot(
        [b, b + 0.5],
        [body_y, body_y + 0.15],
        color="#24577a",
        linewidth=3
    )

    # Nose wheel
    nose = Circle(
        (0, ground_y + 0.13),
        0.13,
        fill=False,
        linewidth=2.5,
        color="black"
    )
    ax.add_patch(nose)

    # Two main wheels: shown as overlapping in side view
    main1 = Circle(
        (a, ground_y + 0.13),
        0.13,
        fill=False,
        linewidth=2.5,
        color="#24577a"
    )
    main2 = Circle(
        (a, ground_y + 0.13),
        0.09,
        fill=False,
        linewidth=1.5,
        linestyle="--",
        color="#24577a"
    )

    ax.add_patch(main1)
    ax.add_patch(main2)

    # Additional tail wheel
    tail = Circle(
        (b, ground_y + 0.13),
        0.13,
        fill=False,
        linewidth=2.5,
        color="black"
    )
    ax.add_patch(tail)

    # Weight at center of gravity
    ax.annotate(
        "",
        xy=(xg, body_y - 0.05),
        xytext=(xg, body_y + 1.15),
        arrowprops=dict(
            arrowstyle="->",
            color="red",
            linewidth=2.5
        )
    )

    ax.text(
        xg + 0.15,
        body_y + 0.85,
        "W",
        color="red",
        fontsize=14,
        fontweight="bold"
    )

    ax.text(
        xg + 0.15,
        body_y + 0.35,
        "G (Center of Gravity)",
        color="red",
        fontsize=9
    )

    # Vertical support reactions
    reaction_positions = [
        (0, "R_N"),
        (a, "R_M = R_M1 + R_M2"),
        (b, "R_T")
    ]

    for x, label in reaction_positions:
        ax.annotate(
            "",
            xy=(x, body_y - 0.1),
            xytext=(x, ground_y + 0.3),
            arrowprops=dict(
                arrowstyle="->",
                color="green",
                linewidth=2.5
            )
        )

        ax.text(
            x + 0.15,
            1.0,
            label,
            color="green",
            fontsize=10,
            fontweight="bold"
        )

    # Wheel labels
    ax.text(
        0,
        ground_y - 0.25,
        "Nose wheel",
        ha="center",
        fontsize=9
    )

    ax.text(
        a,
        ground_y - 0.25,
        "Two main wheels\n(overlap in side view)",
        ha="center",
        fontsize=9
    )

    ax.text(
        b,
        ground_y - 0.25,
        "Additional tail wheel",
        ha="center",
        fontsize=9
    )

    # Distance dimensions
    ax.annotate(
        "",
        xy=(a, -0.45),
        xytext=(0, -0.45),
        arrowprops=dict(arrowstyle="<->", color="black")
    )

    ax.text(
        a / 2,
        -0.65,
        "a",
        ha="center",
        fontsize=11
    )

    ax.annotate(
        "",
        xy=(b, -0.9),
        xytext=(0, -0.9),
        arrowprops=dict(arrowstyle="<->", color="black")
    )

    ax.text(
        b / 2,
        -1.1,
        "b",
        ha="center",
        fontsize=11
    )

    # CG dimension
    ax.annotate(
        "",
        xy=(xg, -1.35),
        xytext=(0, -1.35),
        arrowprops=dict(arrowstyle="<->", color="red")
    )

    ax.text(
        xg / 2,
        -1.55,
        "x_G",
        ha="center",
        color="red",
        fontsize=11
    )

    ax.set_title(
        "Aircraft Free-Body Diagram - Side View (2D)",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Longitudinal position (m)")
    ax.set_yticks([])
    ax.set_xlim(-1, b + 1)
    ax.set_ylim(-1.8, 3.6)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    fig.tight_layout()
    return fig

# ---------------------- HEADER ---------------------------

st.markdown("""
<div class="hero">
    <h1>✈️ Aircraft Landing Gear Solver</h1>
    <p>
        Engineering Statics Project |
        Equilibrium Analysis |
        Free-Body Diagrams |
        Static Determinacy
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------------- SIDEBAR --------------------------

with st.sidebar:
    st.title("Project Information")

    st.markdown("### Aircraft Statics")
    st.write(
        "This application analyzes vertical landing gear "
        "reactions using the equations of equilibrium."
    )

    st.divider()

    st.markdown("### Main Features")
    st.write("• Reaction force calculation")
    st.write("• Static determinacy analysis")
    st.write("• Free-body diagrams")
    st.write("• Equilibrium verification")
    st.write("• CSV results export")
    st.write("• Textbook problem C5–3")

    st.divider()

    st.caption("Engineering Statics Project")


# ---------------------- TABS -----------------------------

tab1, tab2, tab3 = st.tabs([
    "⚙️ Landing Gear Solver",
    "📘 Textbook Problem C5–3",
    "📚 Theory & Equations"
])


# =========================================================
# TAB 1 - MAIN SOLVER
# =========================================================

with tab1:

    st.header("Landing Gear Reaction Calculator")

    st.write(
        "Enter the aircraft weight, center of gravity, "
        "and the coordinates of the landing gear supports."
    )

    col1, col2 = st.columns(2)

    with col1:
        weight = st.number_input(
            "Aircraft Weight W (N)",
            min_value=0.01,
            value=1000.0,
            step=100.0,
            key="main_weight"
        )

        xg = st.number_input(
            "Center of Gravity X (m)",
            value=2.0,
            step=0.5,
            key="main_xg"
        )

    with col2:
        number_of_supports = st.selectbox(
            "Number of Supports",
            [3, 4],
            index=0,
            key="main_support_count"
        )

        yg = st.number_input(
            "Center of Gravity Y (m)",
            value=0.0,
            step=0.5,
            key="main_yg"
        )

    st.subheader("Support Coordinates")

    default_positions = [
        (0.0, 0.0),
        (4.0, -2.0),
        (4.0, 2.0),
        (-1.0, 0.0)
    ]

    support_positions = []

    cols = st.columns(number_of_supports)

    for i in range(number_of_supports):
        with cols[i]:
            st.markdown(f"**Support {i + 1}**")

            sx = st.number_input(
                f"X{i + 1} (m)",
                value=default_positions[i][0],
                step=0.5,
                key=f"support_x_{i}"
            )

            sy = st.number_input(
                f"Y{i + 1} (m)",
                value=default_positions[i][1],
                step=0.5,
                key=f"support_y_{i}"
            )

            support_positions.append((sx, sy))

    st.divider()

    solve_button = st.button(
        "🚀 SOLVE EQUILIBRIUM",
        type="primary",
        use_container_width=True
    )

    if solve_button:

        A, b_vector, rank_A, rank_augmented = calculate_equilibrium(
            weight,
            xg,
            yg,
            support_positions
        )

        is_consistent = rank_A == rank_augmented

        st.session_state["main_A"] = A
        st.session_state["main_b"] = b_vector
        st.session_state["main_rank"] = rank_A
        st.session_state["main_aug_rank"] = rank_augmented
        st.session_state["main_consistent"] = is_consistent
        st.session_state["main_positions"] = support_positions
        st.session_state["main_weight_result"] = weight
        st.session_state["main_xg_result"] = xg
        st.session_state["main_yg_result"] = yg

        if is_consistent and rank_A == number_of_supports:

            reactions = np.linalg.solve(A, b_vector)

            st.session_state["main_reactions"] = reactions
            st.session_state["main_status"] = "unique"

        elif is_consistent:

            st.session_state["main_status"] = "indeterminate"
            st.session_state.pop("main_reactions", None)

        else:

            st.session_state["main_status"] = "inconsistent"
            st.session_state.pop("main_reactions", None)

    if "main_status" in st.session_state:

        st.divider()
        st.subheader("Analysis Results")

        status = st.session_state["main_status"]
        rank_A = st.session_state["main_rank"]
        positions = st.session_state["main_positions"]
        result_weight = st.session_state["main_weight_result"]
        result_xg = st.session_state["main_xg_result"]
        result_yg = st.session_state["main_yg_result"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Number of Supports",
            len(positions)
        )

        c2.metric(
            "Matrix Rank",
            rank_A
        )

        c3.metric(
            "Unknown Reactions",
            len(positions)
        )

        if status == "unique":

            st.success(
                "The system is statically determinate "
                "and has a unique solution."
            )

            reactions = st.session_state["main_reactions"]

            results_df = pd.DataFrame({
                "Support": [
                    f"R{i + 1}" for i in range(len(reactions))
                ],
                "X Position (m)": [
                    p[0] for p in positions
                ],
                "Y Position (m)": [
                    p[1] for p in positions
                ],
                "Reaction (N)": reactions
            })

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            if np.any(reactions < -1e-7):

                st.warning(
                    "One or more calculated reactions are negative. "
                    "A landing gear support normally cannot pull the "
                    "aircraft downward. This may indicate that a support "
                    "loses contact with the ground."
                )

            st.subheader("Equilibrium Verification")

            A = st.session_state["main_A"]
            b_vector = st.session_state["main_b"]

            calculated = A @ reactions
            residual = calculated - b_vector

            v1, v2, v3 = st.columns(3)

            v1.metric(
                "ΣR",
                f"{calculated[0]:.3f} N"
            )

            v2.metric(
                "ΣxR",
                f"{calculated[1]:.3f} N·m"
            )

            v3.metric(
                "ΣyR",
                f"{calculated[2]:.3f} N·m"
            )

            st.write("Equilibrium residual:")

            st.code(
                f"ΣFy residual = {residual[0]:.6f}\n"
                f"ΣMx residual = {residual[1]:.6f}\n"
                f"ΣMy residual = {residual[2]:.6f}"
            )

            st.success(
                "The calculated reactions satisfy the "
                "equilibrium equations within numerical precision."
            )

            st.subheader("Download Results")

            csv_data = results_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇️ Download CSV",
                data=csv_data,
                file_name="landing_gear_results.csv",
                mime="text/csv"
            )

        elif status == "indeterminate":

            st.warning(
                "The system is statically indeterminate."
            )

            st.write(
                "The number of unknown reactions exceeds "
                "the number of independent equilibrium equations."
            )

            degree = len(positions) - rank_A

            st.latex(
                r"""
                \text{Degree of Indeterminacy}
                = n - \text{rank}(A)
                """
            )

            st.latex(
                f"{len(positions)} - {rank_A} = {degree}"
            )

            st.info(
                "Additional information such as deformation "
                "compatibility and support stiffness is required "
                "to determine the individual reactions."
            )

        else:

            st.error(
                "The given loading and support configuration "
                "is inconsistent with the equilibrium equations."
            )

            st.write(
                "Check the support coordinates and the center "
                "of gravity location."
            )

        st.divider()

        st.subheader("Aircraft Support Layout")

        fig = draw_plan_view(
            positions,
            result_xg,
            result_yg,
            result_weight,
            st.session_state.get("main_reactions")
        )

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info(
            "Enter the aircraft data and press SOLVE EQUILIBRIUM "
            "to calculate the reactions."
        )


# =========================================================
# TAB 2 - TEXTBOOK PROBLEM C5-3
# =========================================================

with tab2:

    st.header("Textbook Problem C5–3")

    st.markdown("""
    **Question:**

    Like all aircraft, this jet plane rests on three wheels.
    Why not use an additional wheel at the tail for better support?
    Can you think of any other reason for not including this wheel?

    If there was a fourth tail wheel, draw a free-body diagram
    of the plane from a side (2D) view, and show why one would
    not be able to determine all the wheel reactions using
    the equations of equilibrium.
    """)

    st.divider()

    st.subheader("1. Physical Explanation")

    st.write(
        "An aircraft normally uses three landing gear wheels: "
        "one nose wheel and two main wheels."
    )

    st.write(
        "Adding a fourth tail wheel may appear to provide "
        "better support, but it creates additional structural "
        "and mechanical complexity."
    )

    st.markdown("**Other reasons for not adding the wheel:**")

    reasons = [
        "Additional weight increases the aircraft mass.",
        "More components increase manufacturing and maintenance costs.",
        "Additional landing gear creates more mechanical complexity.",
        "The extra wheel may increase aerodynamic drag.",
        "The load distribution becomes more difficult to determine.",
        "The system may become statically indeterminate."
    ]

    for reason in reasons:
        st.markdown(f"- {reason}")

    st.divider()

    st.subheader("2. Side-View Free-Body Diagram")

    st.write(
        "In the side view, the two main wheels overlap and "
        "are represented by one combined reaction force."
    )

    st.write(
        "Therefore, the three unknown vertical reactions are:"
    )

    st.latex(
        r"""
        R_N,\quad R_M,\quad R_T
        """
    )

    st.write(
        "Where:"
    )

    st.markdown("""
    - \(R_N\): Nose wheel reaction.
    - \(R_M\): Combined reaction of the two main wheels.
    - \(R_T\): Additional tail wheel reaction.
    """)

    st.divider()

    st.subheader("3. Diagram Parameters")

    p1, p2 = st.columns(2)

    with p1:
        c5_weight = st.number_input(
            "Aircraft Weight W (N)",
            min_value=0.01,
            value=10000.0,
            step=500.0,
            key="c5_weight"
        )

        a = st.number_input(
            "Distance from nose wheel to main gear a (m)",
            min_value=0.01,
            value=4.0,
            step=0.5,
            key="c5_a"
        )

    with p2:
        b = st.number_input(
            "Distance from nose wheel to tail wheel b (m)",
            min_value=0.01,
            value=8.0,
            step=0.5,
            key="c5_b"
        )

        xg_c5 = st.number_input(
            "Center of Gravity distance from nose wheel (m)",
            min_value=0.0,
            value=3.0,
            step=0.5,
            key="c5_xg"
        )

    if b <= a:
        st.error(
            "The tail wheel distance b must be greater than "
            "the main gear distance a."
        )
    elif xg_c5 > b:
        st.warning(
            "The center of gravity is beyond the tail wheel. "
            "Check the entered distances."
        )
    else:
        fig_c5 = draw_side_view(
            c5_weight,
            a,
            b,
            xg_c5
        )

        st.pyplot(fig_c5)
        plt.close(fig_c5)

    st.divider()

    st.subheader("4. Equilibrium Equations")

    st.write(
        "For vertical force equilibrium:"
    )

    st.latex(
        r"""
        \sum F_y = 0
        """
    )

    st.latex(
        r"""
        R_N + R_M + R_T - W = 0
        """
    )

    st.write(
        "Taking moments about the nose wheel:"
    )

    st.latex(
        r"""
        \sum M_N = 0
        """
    )

    st.latex(
        r"""
        aR_M + bR_T - x_GW = 0
        """
    )

    st.write(
        "The horizontal force equation provides no additional "
        "independent information because the model includes "
        "only vertical forces."
    )

    st.latex(
        r"""
        \sum F_x = 0
        """
    )

    st.divider()

    st.subheader("5. Static Indeterminacy Analysis")

    st.write(
        "There are three unknown vertical reactions:"
    )

    st.latex(
        r"""
        n = 3
        """
    )

    st.write(
        "There are only two independent equilibrium equations:"
    )

    st.latex(
        r"""
        m = 2
        """
    )

    st.warning(
        "STATICALLY INDETERMINATE TO THE FIRST DEGREE"
    )

    st.latex(
        r"""
        \text{Degree of Indeterminacy}
        = 3 - 2 = 1
        """
    )

    st.write(
        "There are three unknown vertical reactions, "
        "but only two independent equilibrium equations."
    )

    st.info(
        "Therefore, the individual wheel reactions cannot be "
        "determined using equilibrium equations alone. "
        "Additional compatibility and stiffness equations "
        "are required."
    )

    st.divider()

    st.subheader("6. Final Conclusion")

    st.success("""
    Adding a fourth tail wheel creates a statically indeterminate
    system in the simplified side-view vertical-force model.

    Since there are three unknown vertical reactions and only
    two independent equilibrium equations, the reactions cannot
    be uniquely determined by statics alone.

    Additional deformation compatibility and stiffness
    information is necessary.
    """)


# =========================================================
# TAB 3 - THEORY
# =========================================================

with tab3:

    st.header("Theory & Engineering Equations")

    st.subheader("1. What is Static Equilibrium?")

    st.write(
        "A body is in static equilibrium when it remains at rest "
        "and has no linear or angular acceleration."
    )

    st.latex(
        r"""
        \sum \vec{F} = 0
        """
    )

    st.latex(
        r"""
        \sum \vec{M} = 0
        """
    )

    st.divider()

    st.subheader("2. Equilibrium in Two Dimensions")

    st.write(
        "For a rigid body in a two-dimensional system, "
        "the three equations of equilibrium are:"
    )

    st.latex(
        r"""
        \sum F_x = 0
        """
    )

    st.latex(
        r"""
        \sum F_y = 0
        """
    )

    st.latex(
        r"""
        \sum M = 0
        """
    )

    st.divider()

    st.subheader("3. Vertical Reaction Model")

    st.write(
        "For vertical reactions acting at support coordinates "
        "(x, y), the equations become:"
    )

    st.latex(
        r"""
        \sum R_i = W
        """
    )

    st.latex(
        r"""
        \sum x_i R_i = Wx_G
        """
    )

    st.latex(
        r"""
        \sum y_i R_i = Wy_G
        """
    )

    st.write(
        "These equations can be written in matrix form:"
    )

    st.latex(
        r"""
        \begin{bmatrix}
        1 & 1 & \cdots & 1 \\
        x_1 & x_2 & \cdots & x_n \\
        y_1 & y_2 & \cdots & y_n
        \end{bmatrix}
        \begin{bmatrix}
        R_1 \\ R_2 \\ \vdots \\ R_n
        \end{bmatrix}
        =
        \begin{bmatrix}
        W \\ Wx_G \\ Wy_G
        \end{bmatrix}
        """
    )

    st.divider()

    st.subheader("4. Statically Determinate Systems")

    st.write(
        "A system is statically determinate when its unknown "
        "reactions can be uniquely calculated using the "
        "independent equations of equilibrium."
    )

    st.latex(
        r"""
        \text{Number of independent unknowns}
        =
        \text{Number of independent equations}
        """
    )

    st.divider()

    st.subheader("5. Statically Indeterminate Systems")

    st.write(
        "A system is statically indeterminate when the "
        "equilibrium equations alone are insufficient "
        "to determine all unknown reactions."
    )

    st.latex(
        r"""
        \text{Degree of Indeterminacy}
        =
        n - \text{rank}(A)
        """
    )

    st.write(
        "Additional information is needed, such as:"
    )

    st.markdown("""
    - Material properties.
    - Structural stiffness.
    - Deformation compatibility.
    - Support displacement relationships.
    """)

    st.divider()

    st.subheader("6. Important Difference")

    comparison = pd.DataFrame({
        "Determinate System": [
            "Unique reaction solution",
            "Equilibrium equations are sufficient",
            "No additional compatibility equations needed"
        ],
        "Indeterminate System": [
            "Reactions are not uniquely determined by equilibrium alone",
            "Equilibrium equations are insufficient",
            "Compatibility and stiffness information is needed"
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.caption(
        "Aircraft Landing Gear Solver | Engineering Statics"
    )
