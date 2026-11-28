import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

# =========================================================
# AIRCRAFT LANDING GEAR SOLVER
# Engineering Statics Project
# =========================================================

st.set_page_config(
    page_title="Aircraft Landing Gear Solver",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 1. COLORS AND DESIGN
# =========================================================

NAVY = "#142B40"
BLUE = "#2878A5"
STEEL = "#52758B"
LIGHT = "#F1F5F8"
WHITE = "#FFFFFF"
DARK = "#1E293B"
MUTED = "#64748B"
GREEN = "#16845B"
RED = "#C43D3D"
GOLD = "#D69B32"

st.markdown("""
<style>
    /* Main application */
    .stApp {
        background-color: #F1F5F8;
        color: #1E293B;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #F1F5F8;
    }

    [data-testid="stHeader"] {
        background-color: #F1F5F8;
    }

    [data-testid="stMain"] {
        background-color: #F1F5F8;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #142B40;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: #52758B;
    }

    /* Headings and text */
    h1, h2, h3, h4 {
        color: #142B40 !important;
    }

    p, li, label, span {
        color: #1E293B;
    }

    [data-testid="stMarkdownContainer"] {
        color: #1E293B;
    }

    /* Input labels */
    [data-testid="stWidgetLabel"] p {
        color: #142B40 !important;
        font-weight: 600;
    }

    /* Text inputs, number inputs and select boxes */
    div[data-baseweb="input"] {
        background-color: #FFFFFF !important;
    }

    div[data-baseweb="input"] input {
        background-color: #FFFFFF !important;
        color: #142B40 !important;
        -webkit-text-fill-color: #142B40 !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #142B40 !important;
    }

    div[data-baseweb="select"] * {
        color: #142B40 !important;
    }

    /* Dropdown menu */
    ul[data-testid="stSelectboxVirtualDropdown"] {
        background-color: #FFFFFF !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #142B40 !important;
        font-weight: 600;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #2878A5 !important;
        border-bottom-color: #2878A5 !important;
    }

    /* Buttons */
    .stButton button {
        background-color: #142B40;
        color: #FFFFFF !important;
        border: 1px solid #142B40;
        border-radius: 9px;
        font-weight: 600;
        min-height: 44px;
    }

    .stButton button:hover {
        background-color: #2878A5;
        color: #FFFFFF !important;
        border-color: #2878A5;
    }

    .stDownloadButton button {
        background-color: #2878A5;
        color: #FFFFFF !important;
        border-radius: 9px;
    }

    /* Metrics */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #D8E1E8;
        border-radius: 12px;
        padding: 15px;
    }

    [data-testid="stMetricLabel"] {
        color: #52758B !important;
    }

    [data-testid="stMetricValue"] {
        color: #142B40 !important;
    }

    /* Dataframes */
    [data-testid="stDataFrame"] {
        background-color: #FFFFFF;
        border: 1px solid #D8E1E8;
        border-radius: 10px;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Cards */
    .hero {
        background: linear-gradient(115deg, #142B40, #245B7A);
        padding: 30px;
        border-radius: 16px;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: 2.2rem;
        margin-bottom: 8px;
    }

    .hero p {
        color: #E6F0F6 !important;
        font-size: 1rem;
        margin-bottom: 0;
    }

    .info-card {
        background-color: #FFFFFF;
        border: 1px solid #D8E1E8;
        border-left: 5px solid #2878A5;
        padding: 17px;
        border-radius: 10px;
        margin: 10px 0;
        color: #1E293B;
    }

    .section-note {
        color: #64748B;
        font-size: 0.9rem;
    }

    .footer {
        text-align: center;
        color: #64748B;
        padding: 20px;
        border-top: 1px solid #D8E1E8;
        margin-top: 30px;
    }

    /* Radio and checkbox */
    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label {
        color: #142B40 !important;
    }

    /* Code blocks */
    [data-testid="stCode"] {
        background-color: #E8EEF3 !important;
    }

    [data-testid="stCode"] pre {
        color: #142B40 !important;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def calculate_system(weight, xg, yg, supports):

    A = np.array([
        [1.0 for _ in supports],
        [p[0] for p in supports],
        [p[1] for p in supports]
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


def draw_plan_view(supports, xg, yg, weight, reactions=None):

    fig, ax = plt.subplots(figsize=(10, 6))

    xs = [p[0] for p in supports]
    ys = [p[1] for p in supports]

    # Aircraft outline
    if len(supports) >= 3:
        ax.plot(
            xs + [xs[0]],
            ys + [ys[0]],
            linestyle="--",
            color=STEEL,
            alpha=0.6,
            label="Support layout"
        )

    ax.scatter(
        xs,
        ys,
        s=180,
        marker="s",
        color=BLUE,
        edgecolors=NAVY,
        linewidths=1.5,
        label="Landing gear supports",
        zorder=3
    )

    for i, (x, y) in enumerate(supports):

        ax.annotate(
            f"Support {i + 1}",
            (x, y),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=9,
            color=NAVY
        )

        if reactions is not None:
            ax.annotate(
                f"R{i + 1} = {reactions[i]:.2f} N",
                (x, y),
                xytext=(8, -19),
                textcoords="offset points",
                fontsize=8,
                color=GREEN
            )

    ax.scatter(
        [xg],
        [yg],
        color=RED,
        marker="*",
        s=300,
        label="Center of gravity",
        zorder=5
    )

    ax.annotate(
        "CG",
        (xg, yg),
        xytext=(10, 10),
        textcoords="offset points",
        color=RED,
        fontweight="bold"
    )

    ax.set_title(
        "Aircraft Landing Gear - Top View",
        fontsize=14,
        fontweight="bold",
        color=NAVY
    )

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.axis("equal")
    ax.legend()

    ax.text(
        0.02,
        0.02,
        f"Aircraft weight = {weight:.2f} N",
        transform=ax.transAxes,
        fontsize=9,
        bbox=dict(
            facecolor="white",
            edgecolor="#D8E1E8",
            alpha=0.9
        )
    )

    fig.tight_layout()
    return fig


def draw_side_view(weight, a, b, xg):

    fig, ax = plt.subplots(figsize=(13, 6))

    ground_y = 0.35
    body_y = 2.15

    # Ground
    ax.plot(
        [-1, b + 1],
        [ground_y, ground_y],
        color="#333333",
        linewidth=2.5
    )

    # Aircraft fuselage
    fuselage_x = [
        -0.45, 0.0, b * 0.45, b, b + 0.55
    ]

    fuselage_y = [
        body_y, body_y + 0.08,
        body_y, body_y,
        body_y + 0.12
    ]

    ax.plot(
        fuselage_x,
        fuselage_y,
        color=NAVY,
        linewidth=6,
        solid_capstyle="round",
        label="Aircraft fuselage"
    )

    # Simplified nose
    ax.plot(
        [-0.45, -0.9],
        [body_y, body_y - 0.18],
        color=NAVY,
        linewidth=3
    )

    # Simplified tail
    ax.plot(
        [b + 0.35, b + 0.65],
        [body_y + 0.05, body_y + 0.7],
        color=NAVY,
        linewidth=3
    )

    # Nose wheel
    nose_wheel = Circle(
        (0, ground_y + 0.14),
        0.14,
        fill=False,
        edgecolor=NAVY,
        linewidth=2.5
    )
    ax.add_patch(nose_wheel)

    # Two main wheels
    # They overlap in side view; small graphical offset
    # is used only to make both wheels visible.
    main_wheel_1 = Circle(
        (a - 0.10, ground_y + 0.14),
        0.14,
        fill=False,
        edgecolor=BLUE,
        linewidth=2.5
    )

    main_wheel_2 = Circle(
        (a + 0.10, ground_y + 0.14),
        0.14,
        fill=False,
        edgecolor=BLUE,
        linewidth=2.5,
        linestyle="--"
    )

    ax.add_patch(main_wheel_1)
    ax.add_patch(main_wheel_2)

    # Additional tail wheel
    tail_wheel = Circle(
        (b, ground_y + 0.14),
        0.14,
        fill=False,
        edgecolor=NAVY,
        linewidth=2.5
    )
    ax.add_patch(tail_wheel)

    # Weight acting downward at CG
    ax.annotate(
        "",
        xy=(xg, body_y - 0.08),
        xytext=(xg, body_y + 1.25),
        arrowprops=dict(
            arrowstyle="->",
            color=RED,
            linewidth=2.8
        )
    )

    ax.text(
        xg + 0.15,
        body_y + 0.9,
        "W",
        color=RED,
        fontsize=14,
        fontweight="bold"
    )

    ax.text(
        xg + 0.15,
        body_y + 0.45,
        "G - Center of Gravity",
        color=RED,
        fontsize=9
    )

    # Reaction forces
    # Main wheel reactions are separate unknowns,
    # although their actual longitudinal location is the same.
    reactions = [
        (0, "R_N", -0.05),
        (a - 0.10, "R_M1", -0.08),
        (a + 0.10, "R_M2", 0.08),
        (b, "R_T", 0.05)
    ]

    for x, label, offset in reactions:

        ax.annotate(
            "",
            xy=(x, body_y - 0.1),
            xytext=(x, ground_y + 0.32),
            arrowprops=dict(
                arrowstyle="->",
                color=GREEN,
                linewidth=2.4
            )
        )

        ax.text(
            x + offset + 0.08,
            1.05,
            label,
            color=GREEN,
            fontsize=10,
            fontweight="bold",
            ha="center"
        )

    # Wheel labels
    ax.text(
        0,
        0.02,
        "Nose wheel",
        ha="center",
        fontsize=9
    )

    ax.text(
        a,
        0.02,
        "Two main wheels\n(overlap in side view)",
        ha="center",
        fontsize=9
    )

    ax.text(
        b,
        0.02,
        "Additional tail wheel",
        ha="center",
        fontsize=9
    )

    # Dimensions
    dimension_y1 = -0.48
    dimension_y2 = -0.92
    dimension_y3 = -1.36

    ax.annotate(
        "",
        xy=(a, dimension_y1),
        xytext=(0, dimension_y1),
        arrowprops=dict(
            arrowstyle="<->",
            color=NAVY
        )
    )

    ax.text(
        a / 2,
        dimension_y1 - 0.16,
        "a",
        ha="center",
        color=NAVY,
        fontsize=11
    )

    ax.annotate(
        "",
        xy=(b, dimension_y2),
        xytext=(0, dimension_y2),
        arrowprops=dict(
            arrowstyle="<->",
            color=NAVY
        )
    )

    ax.text(
        b / 2,
        dimension_y2 - 0.16,
        "b",
        ha="center",
        color=NAVY,
        fontsize=11
    )

    ax.annotate(
        "",
        xy=(xg, dimension_y3),
        xytext=(0, dimension_y3),
        arrowprops=dict(
            arrowstyle="<->",
            color=RED
        )
    )

    ax.text(
        xg / 2,
        dimension_y3 - 0.16,
        "x_G",
        ha="center",
        color=RED,
        fontsize=11
    )

    ax.set_title(
        "Aircraft Free-Body Diagram - Side View (2D)",
        fontsize=15,
        fontweight="bold",
        color=NAVY,
        pad=15
    )

    ax.set_xlabel("Longitudinal position (m)")
    ax.set_yticks([])
    ax.set_xlim(-1.2, b + 1.0)
    ax.set_ylim(-1.9, 3.8)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    fig.tight_layout()
    return fig


def make_csv(dataframe):
    return dataframe.to_csv(index=False).encode("utf-8")


# =========================================================
# 3. HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <h1>✈️ Aircraft Landing Gear Solver</h1>
    <p>
        ENGINEERING STATICS PROJECT
        <br>
        Equilibrium Analysis | Reaction Forces |
        Free-Body Diagrams | Static Determinacy
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 4. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## ✈️ PROJECT MENU")

    st.markdown("---")

    st.markdown("### Aircraft Statics")

    st.write(
        "An interactive engineering tool for analyzing "
        "aircraft landing gear reactions and static determinacy."
    )

    st.markdown("---")

    st.markdown("### Application Features")

    st.write("✓ Reaction force calculation")
    st.write("✓ Matrix equilibrium analysis")
    st.write("✓ Static determinacy")
    st.write("✓ Free-body diagrams")
    st.write("✓ Equilibrium verification")
    st.write("✓ CSV export")
    st.write("✓ Textbook problem C5–3")

    st.markdown("---")

    st.markdown("### Engineering Topics")

    st.write("• Force equilibrium")
    st.write("• Moment equilibrium")
    st.write("• Support reactions")
    st.write("• Matrix rank")
    st.write("• Compatibility conditions")

    st.markdown("---")

    st.caption("Mechanical Engineering | Statics")


# =========================================================
# 5. NAVIGATION
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "⚙️ Landing Gear Solver",
    "📘 Textbook Problem C5–3",
    "📐 Free-Body Diagram",
    "📚 Theory & Equations"
])


# =========================================================
# TAB 1: MAIN SOLVER
# =========================================================

with tab1:

    st.header("Landing Gear Reaction Calculator")

    st.write(
        "Calculate the vertical reactions at the aircraft "
        "landing gear supports using equilibrium equations."
    )

    st.markdown(
        '<div class="info-card">'
        '<b>Model assumption:</b> All support reactions are vertical. '
        'The aircraft is treated as a rigid body in static equilibrium.'
        '</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        weight = st.number_input(
            "Aircraft Weight W (N)",
            min_value=0.01,
            value=1000.0,
            step=100.0,
            key="solver_weight"
        )

        xg = st.number_input(
            "Center of Gravity X (m)",
            value=2.0,
            step=0.5,
            key="solver_xg"
        )

    with right:

        support_count = st.selectbox(
            "Number of Supports",
            [3, 4],
            index=0,
            key="solver_support_count"
        )

        yg = st.number_input(
            "Center of Gravity Y (m)",
            value=0.0,
            step=0.5,
            key="solver_yg"
        )

    st.subheader("Support Coordinates")

    defaults = [
        (0.0, 0.0),
        (4.0, -2.0),
        (4.0, 2.0),
        (-1.0, 0.0)
    ]

    supports = []
    support_cols = st.columns(support_count)

    for i in range(support_count):

        with support_cols[i]:

            st.markdown(f"**Support {i + 1}**")

            sx = st.number_input(
                f"X{i + 1} (m)",
                value=defaults[i][0],
                step=0.5,
                key=f"solver_sx_{i}"
            )

            sy = st.number_input(
                f"Y{i + 1} (m)",
                value=defaults[i][1],
                step=0.5,
                key=f"solver_sy_{i}"
            )

            supports.append((sx, sy))

    st.divider()

    solve = st.button(
        "🚀 SOLVE EQUILIBRIUM",
        type="primary",
        use_container_width=True
    )

    if solve:

        A, b_vector, rank_A, rank_augmented = calculate_system(
            weight,
            xg,
            yg,
            supports
        )

        st.session_state["solver_A"] = A
        st.session_state["solver_b"] = b_vector
        st.session_state["solver_rank"] = rank_A
        st.session_state["solver_aug_rank"] = rank_augmented
        st.session_state["solver_supports"] = supports
        st.session_state["solver_weight_result"] = weight
        st.session_state["solver_xg_result"] = xg
        st.session_state["solver_yg_result"] = yg

        if rank_A == rank_augmented:

            if rank_A == support_count:

                reactions = np.linalg.solve(A, b_vector)

                st.session_state["solver_status"] = "unique"
                st.session_state["solver_reactions"] = reactions

            else:

                st.session_state["solver_status"] = "indeterminate"
                st.session_state.pop("solver_reactions", None)

        else:

            st.session_state["solver_status"] = "inconsistent"
            st.session_state.pop("solver_reactions", None)

    if "solver_status" in st.session_state:

        st.divider()

        st.subheader("Analysis Results")

        status = st.session_state["solver_status"]
        A = st.session_state["solver_A"]
        b_vector = st.session_state["solver_b"]
        rank_A = st.session_state["solver_rank"]
        positions = st.session_state["solver_supports"]
        result_weight = st.session_state["solver_weight_result"]
        result_xg = st.session_state["solver_xg_result"]
        result_yg = st.session_state["solver_yg_result"]

        c1, c2, c3 = st.columns(3)

        c1.metric("Unknown Reactions", len(positions))
        c2.metric("Matrix Rank", rank_A)
        c3.metric("Independent Equations", rank_A)

        if status == "unique":

            reactions = st.session_state["solver_reactions"]

            st.success(
                "The system is statically determinate "
                "and has a unique solution."
            )

            results = pd.DataFrame({
                "Support": [
                    f"R{i + 1}" for i in range(len(reactions))
                ],
                "X (m)": [p[0] for p in positions],
                "Y (m)": [p[1] for p in positions],
                "Reaction (N)": reactions
            })

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

            if np.any(reactions < -1e-7):

                st.warning(
                    "One or more reactions are negative. "
                    "A wheel normally cannot pull the aircraft downward. "
                    "This may indicate loss of contact at a support."
                )

            st.subheader("Equilibrium Verification")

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

            st.write("Residual errors:")

            st.code(
                f"Force residual = {residual[0]:.8f}\n"
                f"Moment X residual = {residual[1]:.8f}\n"
                f"Moment Y residual = {residual[2]:.8f}"
            )

            if np.allclose(calculated, b_vector):
                st.success(
                    "Equilibrium verification successful."
                )
            else:
                st.error(
                    "Numerical equilibrium verification failed."
                )

            st.download_button(
                "⬇️ Download Results as CSV",
                data=make_csv(results),
                file_name="aircraft_reactions.csv",
                mime="text/csv",
                use_container_width=True
            )

        elif status == "indeterminate":

            degree = len(positions) - rank_A

            st.warning(
                "The system is statically indeterminate."
            )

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
                "Equilibrium equations alone cannot determine "
                "all individual reactions. Additional compatibility "
                "and stiffness information is required."
            )

        else:

            st.error(
                "The system is inconsistent. The entered loading "
                "and support geometry cannot satisfy equilibrium."
            )

            st.write(
                "Check the support coordinates and the center "
                "of gravity position."
            )

        st.divider()

        st.subheader("Support Layout - Top View")

        fig = draw_plan_view(
            positions,
            result_xg,
            result_yg,
            result_weight,
            st.session_state.get("solver_reactions")
        )

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info(
            "Enter the aircraft information and press "
            "SOLVE EQUILIBRIUM to start."
        )


# =========================================================
# TAB 2: TEXTBOOK PROBLEM C5-3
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

    st.subheader("1. Why Does an Aircraft Normally Use Three Wheels?")

    st.write(
        "A conventional tricycle landing gear arrangement "
        "usually consists of one nose wheel and two main wheels."
    )

    st.write(
        "This arrangement provides stable support while keeping "
        "the landing gear system relatively simple and lightweight."
    )

    st.markdown("**Reasons for not adding an extra tail wheel:**")

    reasons = [
        (
            "Additional weight",
            "An extra wheel, strut, and supporting structure "
            "increase the aircraft weight."
        ),
        (
            "Aerodynamic drag",
            "An additional external component can increase "
            "air resistance if it is not properly enclosed."
        ),
        (
            "Cost and maintenance",
            "More landing gear components increase manufacturing, "
            "inspection, and maintenance requirements."
        ),
        (
            "Mechanical complexity",
            "An extra wheel requires additional structural and "
            "mechanical arrangements."
        ),
        (
            "Retraction and storage",
            "The extra wheel may require more space and a more "
            "complex retraction mechanism."
        ),
        (
            "Load distribution",
            "An additional support changes how the aircraft load "
            "is distributed among the landing gear."
        )
    ]

    for title_text, description in reasons:

        st.markdown(
            f'<div class="info-card">'
            f'<b>{title_text}</b><br>{description}'
            f'</div>',
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("2. Interactive Aircraft Parameters")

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
            "Nose to Main Gear Distance a (m)",
            min_value=0.01,
            value=4.0,
            step=0.5,
            key="c5_a"
        )

    with p2:

        b = st.number_input(
            "Nose to Tail Wheel Distance b (m)",
            min_value=0.02,
            value=8.0,
            step=0.5,
            key="c5_b"
        )

        xg_c5 = st.number_input(
            "Nose to Center of Gravity Distance xG (m)",
            min_value=0.0,
            value=3.0,
            step=0.5,
            key="c5_xg"
        )

    if b <= a:

        st.error(
            "The tail wheel must be behind the main landing gear. "
            "Therefore, b must be greater than a."
        )

    elif xg_c5 > b:

        st.warning(
            "The center of gravity is beyond the tail wheel. "
            "Check the entered distances."
        )

    else:

        st.success("The entered geometry is valid.")

        fig = draw_side_view(
            c5_weight,
            a,
            b,
            xg_c5
        )

        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "The two main wheels are shown with a small graphical "
        "separation for visibility. In the idealized side-view "
        "model, both act at the same longitudinal station."
    )

    st.divider()

    st.subheader("3. Identify the Four Wheel Reactions")

    st.write(
        "After adding the tail wheel, the aircraft has four "
        "physical wheels and four unknown vertical reactions:"
    )

    st.latex(
        r"""
        R_N,\quad R_{M1},\quad R_{M2},\quad R_T
        """
    )

    st.markdown("""
    - \(R_N\): Nose wheel reaction.
    - \(R_{M1}\): First main wheel reaction.
    - \(R_{M2}\): Second main wheel reaction.
    - \(R_T\): Additional tail wheel reaction.
    """)

    st.info(
        "The two main wheels overlap in a side-view drawing. "
        "However, their individual reactions are still separate "
        "unknowns unless an additional symmetry or equal-load "
        "condition is explicitly assumed."
    )

    st.divider()

    st.subheader("4. Equations of Equilibrium")

    st.write("Vertical force equilibrium:")

    st.latex(
        r"""
        \sum F_y = 0
        """
    )

    st.latex(
        r"""
        R_N + R_{M1} + R_{M2} + R_T - W = 0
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
        aR_{M1} + aR_{M2} + bR_T - x_G W = 0
        """
    )

    st.write(
        "Horizontal force equilibrium:"
    )

    st.latex(
        r"""
        \sum F_x = 0
        """
    )

    st.write(
        "In this simplified vertical-loading model, there are "
        "no horizontal external forces or unknown horizontal "
        "reactions. Therefore, the horizontal equation provides "
        "no additional information for the four vertical reactions."
    )

    st.divider()

    st.subheader("5. Matrix Representation")

    st.write(
        "The two independent equations can be written as:"
    )

    st.latex(
        r"""
        \begin{bmatrix}
        1 & 1 & 1 & 1 \\
        0 & a & a & b
        \end{bmatrix}
        \begin{bmatrix}
        R_N \\
        R_{M1} \\
        R_{M2} \\
        R_T
        \end{bmatrix}
        =
        \begin{bmatrix}
        W \\
        x_G W
        \end{bmatrix}
        """
    )

    st.divider()

    st.subheader("6. Static Indeterminacy Analysis")

    st.write("Number of unknown vertical wheel reactions:")

    st.latex(
        r"""
        n = 4
        """
    )

    st.write("Number of independent equilibrium equations:")

    st.latex(
        r"""
        m = 2
        """
    )

    st.warning(
        "THE SYSTEM IS STATICALLY INDETERMINATE"
    )

    st.latex(
        r"""
        \text{Degree of Indeterminacy}
        = 4 - 2 = 2
        """
    )

    st.write(
        "There are four unknown individual wheel reactions, "
        "but only two independent equilibrium equations."
    )

    st.success(
        "The degree of static indeterminacy is TWO "
        "for the four individual wheel reactions."
    )

    st.divider()

    st.subheader("7. What If the Main Wheel Reactions Are Combined?")

    st.write(
        "In the side view, the two main wheel reactions can be "
        "represented by one resultant:"
    )

    st.latex(
        r"""
        R_M = R_{M1} + R_{M2}
        """
    )

    st.write(
        "The equations then become:"
    )

    st.latex(
        r"""
        R_N + R_M + R_T = W
        """
    )

    st.latex(
        r"""
        aR_M + bR_T = x_G W
        """
    )

    st.write(
        "This gives three grouped unknowns and two independent "
        "equations, so the grouped model has degree one. "
        "However, it still cannot determine how the main-wheel "
        "resultant is divided between the two individual wheels."
    )

    st.divider()

    st.subheader("8. What Additional Information Is Required?")

    st.write(
        "To determine all individual wheel reactions, "
        "equilibrium equations must be supplemented by "
        "additional structural information, such as:"
    )

    st.markdown("""
    - Deformation compatibility conditions.
    - Stiffness of the landing gear struts.
    - Structural material properties.
    - Support displacement relationships.
    """)

    st.divider()

    st.subheader("9. Final Answer")

    st.markdown("""
    <div class="info-card">
    <b>Conclusion:</b><br><br>

    Adding a fourth tail wheel introduces another support and
    changes the load distribution of the aircraft.

    In the side-view vertical-force model, there are four unknown
    individual wheel reactions but only two independent
    equilibrium equations.

    Therefore, the system is statically indeterminate to the
    second degree when all four individual reactions are considered.

    The equilibrium equations alone cannot determine every
    individual wheel reaction. Additional compatibility and
    stiffness information is required.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# TAB 3: FREE-BODY DIAGRAM
# =========================================================

with tab3:

    st.header("Free-Body Diagram - C5–3")

    st.write(
        "This section focuses on the side-view free-body diagram "
        "required by the textbook question."
    )

    st.markdown("""
    The diagram represents:
    - The aircraft body.
    - Nose wheel.
    - Two main wheels.
    - Additional tail wheel.
    - Aircraft weight acting at the center of gravity.
    - Four individual vertical wheel reactions.
    - Important longitudinal distances.
    """)

    diagram_weight = st.number_input(
        "Weight W (N)",
        min_value=0.01,
        value=10000.0,
        step=500.0,
        key="diagram_weight"
    )

    d1, d2 = st.columns(2)

    with d1:

        diagram_a = st.number_input(
            "Distance a (m)",
            min_value=0.01,
            value=4.0,
            step=0.5,
            key="diagram_a"
        )

    with d2:

        diagram_b = st.number_input(
            "Distance b (m)",
            min_value=0.02,
            value=8.0,
            step=0.5,
            key="diagram_b"
        )

    diagram_xg = st.number_input(
        "Center of Gravity xG (m)",
        min_value=0.0,
        value=3.0,
        step=0.5,
        key="diagram_xg"
    )

    if diagram_b <= diagram_a:

        st.error(
            "Distance b must be greater than distance a."
        )

    elif diagram_xg > diagram_b:

        st.warning(
            "The center of gravity is beyond the tail wheel."
        )

    else:

        fig = draw_side_view(
            diagram_weight,
            diagram_a,
            diagram_b,
            diagram_xg
        )

        st.pyplot(fig)
        plt.close(fig)

        st.download_button(
            "⬇️ Download FBD Diagram",
            data=fig_to_png(
                draw_side_view(
                    diagram_weight,
                    diagram_a,
                    diagram_b,
                    diagram_xg
                )
            ),
            file_name="aircraft_free_body_diagram.png",
            mime="image/png"
        )

    st.divider()

    st.subheader("Force Legend")

    legend = pd.DataFrame({
        "Symbol": ["W", "R_N", "R_M1", "R_M2", "R_T"],
        "Meaning": [
            "Aircraft weight",
            "Nose wheel reaction",
            "First main wheel reaction",
            "Second main wheel reaction",
            "Additional tail wheel reaction"
        ],
        "Direction": [
            "Downward",
            "Upward",
            "Upward",
            "Upward",
            "Upward"
        ]
    })

    st.dataframe(
        legend,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# TAB 4: THEORY
# =========================================================

with tab4:

    st.header("Theory & Engineering Equations")

    st.subheader("1. Static Equilibrium")

    st.write(
        "A rigid body is in static equilibrium when the resultant "
        "force and resultant moment acting on it are zero."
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

    st.subheader("2. Two-Dimensional Equilibrium")

    st.write(
        "For a rigid body in two dimensions, the three "
        "equilibrium equations are:"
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

    st.subheader("3. Vertical Reaction Equilibrium")

    st.write(
        "For vertical support reactions acting at positions "
        "(x, y), the equilibrium equations are:"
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

    st.write("Matrix representation:")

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

    st.subheader("4. Statically Determinate System")

    st.write(
        "A statically determinate system has enough independent "
        "equilibrium equations to calculate all unknown reactions."
    )

    st.latex(
        r"""
        n = \text{rank}(A)
        """
    )

    st.divider()

    st.subheader("5. Statically Indeterminate System")

    st.write(
        "A statically indeterminate system has more unknown "
        "reactions than independent equilibrium equations."
    )

    st.latex(
        r"""
        D_s = n - \text{rank}(A)
        """
    )

    st.write(
        "Additional compatibility and stiffness equations "
        "are required."
    )

    st.divider()

    st.subheader("6. Comparison")

    comparison = pd.DataFrame({
        "Determinate": [
            "Unique solution",
            "Equilibrium equations are sufficient",
            "No extra compatibility equations required"
        ],
        "Indeterminate": [
            "Not uniquely solved by equilibrium alone",
            "Equilibrium equations are insufficient",
            "Compatibility and stiffness information required"
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("7. Engineering Applications")

    st.write("""
    Static determinacy is important in:
    - Aircraft landing gear design.
    - Bridges and structural frames.
    - Mechanical support systems.
    - Machine foundations.
    - Load distribution and structural safety.
    """)


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <b>Aircraft Landing Gear Solver</b><br>
    Engineering Statics Project<br>
    Mechanical Engineering
</div>
""", unsafe_allow_html=True)
