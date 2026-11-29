import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import io

# ============================================================
# AIRCRAFT LANDING GEAR SOLVER
# Integrated Engineering Statics Application
# Textbook Problem C5-3
# ============================================================

st.set_page_config(
    page_title="Aircraft Landing Gear Solver",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 1. COLORS AND THEME
# ============================================================

NAVY = "#142B40"
BLUE = "#2878A5"
STEEL = "#52758B"
LIGHT = "#F1F5F8"
GREEN = "#16845B"
RED = "#C43D3D"
GOLD = "#D69B32"

st.markdown("""
<style>
.stApp {
    background-color: #F1F5F8;
    color: #1E293B;
}
.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
}
[data-testid="stSidebar"] {
    background-color: #142B40;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.hero {
    background: linear-gradient(115deg,#142B40,#2878A5);
    padding: 28px;
    border-radius: 15px;
    margin-bottom: 20px;
}
.hero h1 {
    color: white !important;
}
.hero p {
    color: #E6F0F6 !important;
}
.info-card {
    background: white;
    border-left: 5px solid #2878A5;
    padding: 15px;
    border-radius: 9px;
    margin: 10px 0;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 12px;
    border-radius: 10px;
    border: 1px solid #D8E1E8;
}
.stButton button, .stDownloadButton button {
    background: #142B40;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. SHARED DATA
# All pages use the SAME values.
# ============================================================

DEFAULTS = {
    "weight": 10000.0,
    "support_count": 3,
    "a": 4.0,
    "b": 8.0,
    "track": 4.0,
    "xg": 3.0,
    "yg": 0.0
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 3. SHARED INPUT PANEL
# This is the only place where shared inputs are edited.
# Every page automatically uses the updated values.
# ============================================================

st.markdown("""
<div class="hero">
<h1>✈️ Aircraft Landing Gear Solver</h1>
<p>
ENGINEERING STATICS PROJECT<br>
Integrated Calculations | Equilibrium | Reaction Forces |
Free Body Diagrams | Static Determinacy
</p>
</div>
""", unsafe_allow_html=True)

with st.expander("⚙️ GLOBAL AIRCRAFT SETTINGS — EDIT HERE", expanded=True):

    st.info(
        "These are the main aircraft settings. "
        "Any change here is automatically reflected in all application tabs."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.number_input(
            "Aircraft Weight W (N)",
            min_value=0.01,
            step=500.0,
            key="weight"
        )

    with c2:
        st.selectbox(
            "Number of Supports",
            [3, 4],
            key="support_count"
        )

    with c3:
        st.number_input(
            "Nose-to-CG Distance xG (m)",
            min_value=0.0,
            step=0.5,
            key="xg"
        )

    c4, c5, c6 = st.columns(3)

    with c4:
        st.number_input(
            "Nose-to-Main Gear Distance a (m)",
            min_value=0.01,
            step=0.5,
            key="a"
        )

    with c5:
        st.number_input(
            "Nose-to-Tail Distance b (m)",
            min_value=0.02,
            step=0.5,
            key="b"
        )

    with c6:
        st.number_input(
            "Distance Between Main Wheels (m)",
            min_value=0.01,
            step=0.5,
            key="track"
        )

    st.number_input(
        "CG Lateral Position yG (m)",
        step=0.5,
        key="yg"
    )


# Read the current shared values

W = st.session_state.weight
N = st.session_state.support_count
a = st.session_state.a
b = st.session_state.b
track = st.session_state.track
xg = st.session_state.xg
yg = st.session_state.yg

valid_geometry = (
    b > a and
    xg <= b and
    track > 0
)

# ============================================================
# 4. SUPPORT COORDINATES
# ============================================================

def get_supports():

    supports = [
        (0.0, 0.0),                 # Nose wheel
        (a, -track / 2),            # Main wheel 1
        (a, track / 2)              # Main wheel 2
    ]

    if N == 4:
        supports.append((b, 0.0))   # Tail wheel

    return supports


supports = get_supports()


# ============================================================
# 5. EQUILIBRIUM MATRIX
# 3D VERTICAL REACTION MODEL
# ============================================================

def equilibrium_matrix(weight, xg, yg, supports):

    A = np.array([
        [1.0 for p in supports],
        [p[0] for p in supports],
        [p[1] for p in supports]
    ], dtype=float)

    rhs = np.array([
        weight,
        weight * xg,
        weight * yg
    ], dtype=float)

    return A, rhs


def analyze_equilibrium(weight, xg, yg, supports):

    A, rhs = equilibrium_matrix(
        weight, xg, yg, supports
    )

    rank = np.linalg.matrix_rank(A)
    rank_aug = np.linalg.matrix_rank(
        np.column_stack((A, rhs))
    )

    unknowns = len(supports)

    degree = unknowns - rank

    result = {
        "A": A,
        "rhs": rhs,
        "rank": rank,
        "rank_aug": rank_aug,
        "unknowns": unknowns,
        "degree": degree,
        "reactions": None,
        "status": None
    }

    if rank != rank_aug:
        result["status"] = "inconsistent"

    elif rank == unknowns:

        result["reactions"] = np.linalg.solve(A, rhs)
        result["status"] = "unique"

    else:
        result["status"] = "indeterminate"

    return result


# ============================================================
# 6. SIDE VIEW FREE BODY DIAGRAM
# Supports change automatically between 3 and 4.
# ============================================================

def plot_side_fbd(weight, a, b, xg, N):

    fig, ax = plt.subplots(figsize=(12, 6))

    ground = 0.35
    body = 2.2

    # Ground
    ax.plot(
        [-1, b + 1],
        [ground, ground],
        color="#333333",
        linewidth=2.5
    )

    # Fuselage
    fuselage = Polygon(
        [
            (-0.8, body),
            (-0.4, body + 0.12),
            (b * 0.55, body + 0.10),
            (b + 0.65, body + 0.12),
            (b + 0.8, body),
            (b + 0.5, body - 0.12),
            (-0.6, body - 0.12)
        ],
        closed=True,
        facecolor="#DCE8EF",
        edgecolor=NAVY,
        linewidth=2
    )

    ax.add_patch(fuselage)

    # Nose
    ax.plot(
        [-0.8, -1.0],
        [body, body - 0.15],
        color=NAVY,
        linewidth=3
    )

    # Tail
    ax.plot(
        [b + 0.55, b + 0.75],
        [body, body + 0.6],
        color=NAVY,
        linewidth=3
    )

    # Wing
    wing = Polygon(
        [
            (a - 0.9, body),
            (a + 1.0, body),
            (a + 0.45, body - 0.32),
            (a - 0.5, body - 0.32)
        ],
        closed=True,
        facecolor="#A9C6D9",
        edgecolor=STEEL,
        linewidth=1.5
    )

    ax.add_patch(wing)

    # Wheel positions in the side projection.
    # The two main wheels are separated slightly only
    # for visual clarity. Their real x-coordinate is a.

    wheel_data = [
        (0.0, "Nose wheel", "R_N"),
        (a - 0.13, "Main wheel 1", "R_M1"),
        (a + 0.13, "Main wheel 2", "R_M2")
    ]

    if N == 4:
        wheel_data.append(
            (b, "Tail wheel", "R_T")
        )

    # Draw wheels
    for x, label, reaction in wheel_data:

        ax.add_patch(
            Circle(
                (x, ground + 0.14),
                0.14,
                fill=False,
                edgecolor=BLUE,
                linewidth=2.5,
                zorder=5
            )
        )

    # Aircraft weight
    weight_length = 0.8 + min(weight / 15000, 0.8)

    ax.annotate(
        "",
        xy=(xg, body - 0.05),
        xytext=(xg, body + weight_length),
        arrowprops={
            "arrowstyle": "->",
            "color": RED,
            "lw": 3
        },
        zorder=7
    )

    ax.text(
        xg + 0.15,
        body + weight_length,
        f"W = {weight:,.1f} N",
        color=RED,
        weight="bold",
        fontsize=10
    )

    # Center of gravity
    ax.scatter(
        [xg],
        [body],
        marker="*",
        s=240,
        color=GOLD,
        edgecolors=NAVY,
        zorder=8
    )

    ax.text(
        xg + 0.15,
        body + 0.15,
        "G (Center of Gravity)",
        color=RED,
        fontsize=9
    )

    # Reaction arrows
    for x, label, reaction in wheel_data:

        ax.annotate(
            "",
            xy=(x, body - 0.28),
            xytext=(x, ground + 0.20),
            arrowprops={
                "arrowstyle": "->",
                "color": GREEN,
                "lw": 2.5
            },
            zorder=6
        )

        ax.text(
            x,
            1.15,
            reaction,
            ha="center",
            color=GREEN,
            weight="bold",
            fontsize=10
        )

        ax.text(
            x,
            0.95,
            "Unknown",
            ha="center",
            color=STEEL,
            fontsize=8
        )

    # Dimensions
    dimension_data = [
        (0, a, "a"),
        (0, b, "b"),
        (0, xg, "xG")
    ]

    for i, (start, end, label) in enumerate(dimension_data):

        y = -0.25 - i * 0.35

        ax.annotate(
            "",
            xy=(end, y),
            xytext=(start, y),
            arrowprops={
                "arrowstyle": "<->",
                "color": NAVY
            }
        )

        ax.text(
            end / 2 if end != 0 else 0.1,
            y - 0.13,
            label,
            ha="center",
            fontsize=9,
            color=NAVY
        )

    title = (
        "3-Support Aircraft — Side View"
        if N == 3
        else "4-Support Aircraft — Side View"
    )

    ax.set_title(
        title,
        fontsize=14,
        weight="bold",
        color=NAVY
    )

    ax.set_xlabel("Longitudinal Position (m)")
    ax.set_yticks([])

    ax.set_xlim(-1.5, b + 1.3)
    ax.set_ylim(-1.5, 5.0)

    ax.grid(axis="x", linestyle="--", alpha=0.3)

    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)

    fig.tight_layout()

    return fig


# ============================================================
# 7. TOP VIEW
# ============================================================

def plot_top_view(supports, xg, yg, weight, reactions=None):

    fig, ax = plt.subplots(figsize=(9, 5.5))

    xs = [p[0] for p in supports]
    ys = [p[1] for p in supports]

    ax.scatter(
        xs, ys,
        s=170,
        marker="s",
        color=BLUE,
        edgecolors=NAVY,
        label="Supports"
    )

    for i, (x, y) in enumerate(supports):

        ax.annotate(
            f"Support {i+1}",
            (x, y),
            xytext=(7, 9),
            textcoords="offset points"
        )

        if reactions is not None:
            ax.annotate(
                f"R{i+1}={reactions[i]:.1f} N",
                (x, y),
                xytext=(7, -18),
                textcoords="offset points",
                color=GREEN,
                fontsize=8
            )

    ax.scatter(
        [xg], [yg],
        marker="*",
        s=260,
        color=RED,
        label="Center of Gravity"
    )

    ax.set_title(
        "Aircraft Landing Gear — Top View",
        color=NAVY,
        weight="bold"
    )

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")

    ax.grid(True, linestyle="--", alpha=0.35)
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.axvline(0, color="gray", linewidth=0.7)

    ax.set_aspect("equal", adjustable="datalim")
    ax.legend()

    fig.tight_layout()

    return fig


# ============================================================
# 8. CALCULATIONS
# ============================================================

if not valid_geometry:

    st.error(
        "Invalid geometry! Make sure b > a and xG ≤ b."
    )

    st.stop()

result = analyze_equilibrium(
    W, xg, yg, supports
)


# ============================================================
# 9. APPLICATION TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "⚙️ Landing Gear Solver",
    "📘 Textbook C5-3",
    "📐 Free Body Diagram",
    "📚 Theory & Equations"
])


# ============================================================
# TAB 1 — SOLVER
# ============================================================

with tab1:

    st.header("Landing Gear Reaction Solver")

    st.info(
        "This page uses the same aircraft data shown in "
        "Global Aircraft Settings above. "
        "Changing the shared data updates this calculation."
    )

    m1, m2, m3 = st.columns(3)

    m1.metric("Aircraft Weight", f"{W:,.2f} N")
    m2.metric("Number of Supports", N)
    m3.metric("Matrix Rank", result["rank"])

    st.subheader("1. Support Coordinates")

    df_supports = pd.DataFrame({
        "Support": [
            f"R{i+1}" for i in range(N)
        ],
        "X (m)": [
            p[0] for p in supports
        ],
        "Y (m)": [
            p[1] for p in supports
        ]
    })

    st.dataframe(
        df_supports,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("2. Equilibrium Equations")

    st.markdown("**Equation 1: Vertical Force Equilibrium**")

    st.latex(r"\sum F_z=0")

    st.latex(
        r"\boxed{\sum R_i-W=0}"
    )

    st.write(
        "Meaning: The aircraft is not moving upward or downward. "
        "Therefore, the total upward wheel reactions must equal "
        "the aircraft weight."
    )

    st.markdown("**Equation 2: Moment Equilibrium About Y-axis**")

    st.latex(
        r"\sum x_iR_i=Wx_G"
    )

    st.write(
        "Meaning: The aircraft must not rotate about the Y-axis. "
        "The moments produced by the wheels must balance the "
        "moment produced by the aircraft weight."
    )

    st.markdown("**Equation 3: Moment Equilibrium About X-axis**")

    st.latex(
        r"\sum y_iR_i=Wy_G"
    )

    st.write(
        "Meaning: The aircraft must not rotate sideways. "
        "The left and right wheel reactions must balance the "
        "moment caused by the lateral position of the center "
        "of gravity."
    )

    st.divider()

    st.subheader("3. Matrix Method")

    st.write(
        "We organize all unknown reactions into a matrix. "
        "This makes it easier to solve the equations together."
    )

    st.latex(
        r"""
        \begin{bmatrix}
        1&1&\cdots&1\\
        x_1&x_2&\cdots&x_n\\
        y_1&y_2&\cdots&y_n
        \end{bmatrix}
        \begin{bmatrix}
        R_1\\R_2\\\vdots\\R_n
        \end{bmatrix}
        =
        \begin{bmatrix}
        W\\Wx_G\\Wy_G
        \end{bmatrix}
        """
    )

    st.write("The numerical coefficient matrix is:")

    st.dataframe(
        pd.DataFrame(
            result["A"],
            index=["Vertical Force", "Moment Y", "Moment X"],
            columns=[f"R{i+1}" for i in range(N)]
        ),
        use_container_width=True
    )

    st.divider()

    st.subheader("4. Solution")

    if result["status"] == "unique":

        reactions = result["reactions"]

        st.success(
            "A unique solution was found!"
        )

        reaction_df = pd.DataFrame({
            "Reaction": [
                f"R{i+1}" for i in range(N)
            ],
            "Magnitude (N)": reactions
        })

        st.dataframe(
            reaction_df,
            use_container_width=True,
            hide_index=True
        )

        for i, value in enumerate(reactions):

            st.metric(
                f"Reaction R{i+1}",
                f"{value:,.3f} N"
            )

        if np.any(reactions < -1e-7):

            st.warning(
                "A negative reaction was calculated. "
                "This means the assumed support contact is not "
                "physically valid under the simple wheel-contact "
                "model. Check the CG position and support geometry."
            )

        calculated = result["A"] @ reactions

        st.subheader("5. Equilibrium Verification")

        st.write(
            "We substitute the calculated reactions back into "
            "the equilibrium equations to check the result."
        )

        st.latex(
            r"\text{Residual}=A R-b"
        )

        residual = calculated - result["rhs"]

        st.code(
            f"Vertical force residual = {residual[0]:.8g}\n"
            f"Moment Y residual = {residual[1]:.8g}\n"
            f"Moment X residual = {residual[2]:.8g}"
        )

        if np.allclose(calculated, result["rhs"]):
            st.success(
                "All three equilibrium equations are satisfied."
            )

        st.download_button(
            "Download Reaction Results CSV",
            data=reaction_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="aircraft_reactions.csv",
            mime="text/csv"
        )

    elif result["status"] == "indeterminate":

        st.warning(
            "The system is statically indeterminate."
        )

        st.metric(
            "Degree of Static Indeterminacy",
            result["degree"]
        )

        st.latex(
            r"D_s=n-\operatorname{rank}(A)"
        )

        st.latex(
            f"D_s={N}-{result['rank']}={result['degree']}"
        )

        st.write(
            "There are more unknown wheel reactions than "
            "independent equilibrium equations. Therefore, "
            "equilibrium alone cannot determine every reaction."
        )

        st.info(
            "Additional information about structural stiffness "
            "and deformation compatibility is needed."
        )

    else:

        st.error(
            "The system is inconsistent. The entered CG position "
            "and support arrangement cannot satisfy equilibrium."
        )

    st.divider()

    st.subheader("6. Aircraft Layout — Top View")

    fig = plot_top_view(
        supports,
        xg,
        yg,
        W,
        result["reactions"]
    )

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# TAB 2 — TEXTBOOK PROBLEM
# ============================================================

with tab2:

    st.header("Textbook Problem C5-3")

    st.markdown("""
    **Why does the aircraft normally rest on three wheels
    instead of adding a fourth wheel at the tail?**

    The question investigates the relationship between
    the number of supports and the number of independent
    equilibrium equations.
    """)

    st.divider()

    st.subheader("1. Why not add another tail wheel?")

    explanations = [
        (
            "Additional Weight",
            "An extra wheel and its supporting structure "
            "increase the aircraft's total weight."
        ),
        (
            "Aerodynamic Drag",
            "Additional external components can increase "
            "air resistance."
        ),
        (
            "Cost",
            "More wheels and mechanical components increase "
            "manufacturing and maintenance costs."
        ),
        (
            "Mechanical Complexity",
            "An additional landing gear assembly requires "
            "more components and structural connections."
        ),
        (
            "Retraction Space",
            "An extra wheel may require additional space "
            "inside the aircraft."
        ),
        (
            "Load Distribution",
            "The additional support changes the way the "
            "aircraft load is distributed."
        )
    ]

    for title, explanation in explanations:

        st.markdown(
            f"""
            <div class="info-card">
            <b>{title}</b><br>
            {explanation}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("2. Compare Three and Four Supports")

    st.write(
        "Use the global settings above to switch between "
        "the two configurations."
    )

    if N == 3:

        st.success(
            "Current configuration: THREE SUPPORTS."
        )

        st.write(
            "In the full three-dimensional vertical-reaction "
            "model, three non-collinear supports can provide "
            "three independent equations for three reactions."
        )

    else:

        st.warning(
            "Current configuration: FOUR SUPPORTS."
        )

        st.write(
            "Four individual vertical reactions are unknown, "
            "but the full 3D vertical-reaction model provides "
            "only three independent equilibrium equations."
        )

    st.divider()

    st.subheader("3. Side View: Two-Dimensional Analysis")

    st.write(
        "In a side view, the two main wheels have the same "
        "longitudinal position. Their separate reactions "
        "cannot be distinguished using the side-view equations."
    )

    st.latex(
        r"\sum F_y=0"
    )

    st.latex(
        r"R_N+R_{M1}+R_{M2}+R_T-W=0"
    )

    st.latex(
        r"\sum M_N=0"
    )

    st.latex(
        r"a(R_{M1}+R_{M2})+bR_T-x_GW=0"
    )

    if N == 3:

        st.info(
            "For three individual wheels, the side-view model "
            "has three unknown reactions and two independent "
            "equations. It cannot separate the two main-wheel "
            "reactions. The full 3D model can use the lateral "
            "moment equation to determine them."
        )

    else:

        st.warning(
            "For four individual wheels, the side-view model "
            "has four unknown reactions and two independent "
            "equations. The degree of indeterminacy is two."
        )

        st.latex(
            r"D_s=4-2=2"
        )

    st.divider()

    st.subheader("4. Why is the system indeterminate?")

    st.write(
        "Imagine that we have four unknown numbers, but only "
        "two independent equations. There is not enough "
        "information to calculate all four numbers uniquely."
    )

    st.write(
        "This is exactly what happens when we add a fourth "
        "wheel in the side-view model."
    )

    st.latex(
        r"\text{Unknowns}=4"
    )

    st.latex(
        r"\text{Independent equations}=2"
    )

    st.latex(
        r"D_s=4-2=2"
    )

    st.divider()

    st.subheader("5. What additional information is required?")

    st.write("""
    We need information about:

    - Landing gear stiffness.
    - Structural deformation.
    - Compatibility of displacements.
    - Material properties.
    - How the load is distributed between the supports.

    These additional relationships help determine the
    individual reactions.
    """)

    st.divider()

    st.subheader("6. Final Answer")

    st.success("""
    Adding a fourth tail wheel increases the number of
    unknown support reactions. In the 2D side-view model,
    four individual vertical reactions must be determined
    using only two independent equilibrium equations.

    Therefore, the system is statically indeterminate
    to the second degree. Additional compatibility and
    stiffness information is necessary.

    An extra wheel also increases weight, cost, mechanical
    complexity, and potentially aerodynamic drag.
    """)


# ============================================================
# TAB 3 — FREE BODY DIAGRAM
# ============================================================

with tab3:

    st.header("Interactive Free Body Diagram")

    st.info(
        "This diagram uses the same global aircraft settings "
        "as the Landing Gear Solver and Textbook Problem tabs."
    )

    st.subheader("Current Aircraft Configuration")

    c1, c2, c3 = st.columns(3)

    c1.metric("Weight", f"{W:,.2f} N")
    c2.metric("Supports", N)
    c3.metric("CG Position", f"{xg:.2f} m")

    st.divider()

    st.subheader("Side View — 2D")

    fig = plot_side_fbd(
        W, a, b, xg, N
    )

    st.pyplot(fig)

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=220,
        bbox_inches="tight"
    )

    buffer.seek(0)

    st.download_button(
        "Download Side View PNG",
        data=buffer.getvalue(),
        file_name=f"aircraft_{N}_supports_side_view.png",
        mime="image/png"
    )

    plt.close(fig)

    st.divider()

    st.subheader("Top View — 3D Support Layout")

    fig2 = plot_top_view(
        supports,
        xg,
        yg,
        W,
        result["reactions"]
    )

    st.pyplot(fig2)
    plt.close(fig2)

    st.divider()

    st.subheader("Force Legend")

    force_data = [
        ["W", "Aircraft weight", "Downward"],
        ["R_N", "Nose wheel reaction", "Upward"],
        ["R_M1", "First main wheel reaction", "Upward"],
        ["R_M2", "Second main wheel reaction", "Upward"]
    ]

    if N == 4:
        force_data.append(
            ["R_T", "Tail wheel reaction", "Upward"]
        )

    st.dataframe(
        pd.DataFrame(
            force_data,
            columns=["Symbol", "Meaning", "Direction"]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The green arrows represent unknown support reactions. "
        "Their numerical magnitudes are only shown when the "
        "equilibrium model has a unique solution."
    )


# ============================================================
# TAB 4 — THEORY AND BEGINNER EXPLANATIONS
# ============================================================

with tab4:

    st.header("Statics Theory — Explained From Zero")

    st.subheader("1. What is a Free Body Diagram?")

    st.write("""
    A Free Body Diagram (FBD) is a drawing in which we
    isolate an object and show all external forces acting
    on it.

    For our aircraft:

    - Weight acts downward.
    - Each wheel produces an upward support reaction.
    - Each reaction represents the force exerted by the ground
      on the aircraft.
    """)

    st.subheader("2. What is Equilibrium?")

    st.write("""
    Equilibrium means that the aircraft is not accelerating
    and is not rotating.

    Therefore, two conditions must be satisfied:
    """)

    st.latex(
        r"\sum \vec{F}=0"
    )

    st.latex(
        r"\sum \vec{M}=0"
    )

    st.subheader("3. What is a Reaction Force?")

    st.write("""
    When the aircraft rests on the ground, the ground pushes
    upward against each wheel.

    We call this force a support reaction.

    We use the symbol R because its magnitude is initially
    unknown and must be calculated.
    """)

    st.subheader("4. The Three Equilibrium Equations")

    with st.expander("Equation 1 — Vertical Force"):

        st.latex(
            r"\sum F_z=0"
        )

        st.latex(
            r"\sum R_i=W"
        )

        st.write("""
        Think about a plane standing on the ground.

        Its weight pushes downward.

        The wheels push upward.

        If the total upward force is not equal to the weight,
        the aircraft would accelerate vertically.

        Therefore, all upward reactions together must equal W.
        """)

    with st.expander("Equation 2 — Moment About Y"):

        st.latex(
            r"\sum x_iR_i=Wx_G"
        )

        st.write("""
        A force can cause rotation.

        The further a force acts from a reference axis,
        the larger its moment.

        The wheel reactions must balance the moment caused
        by the aircraft weight.

        Here, x represents the horizontal distance from
        the nose reference point.
        """)

    with st.expander("Equation 3 — Moment About X"):

        st.latex(
            r"\sum y_iR_i=Wy_G"
        )

        st.write("""
        This equation checks the side-to-side balance.

        If the center of gravity moves toward the right,
        the right-side support reactions must adjust.

        The equation ensures that the aircraft does not
        rotate sideways.
        """)

    st.subheader("5. What is Static Determinacy?")

    st.write("""
    Static determinacy tells us whether the equilibrium
    equations provide enough information to calculate
    every unknown reaction.
    """)

    st.latex(
        r"D_s=n-\operatorname{rank}(A)"
    )

    st.write("""
    Where:

    - n = Number of unknown reactions.
    - rank(A) = Number of independent equations represented
      by the coefficient matrix.
    """)

    st.subheader("6. Determinate vs. Indeterminate")

    st.markdown("""
    **Statically Determinate**

    The equations are sufficient to calculate all unknown
    reactions uniquely.

    **Statically Indeterminate**

    The equations are not sufficient. We need additional
    information about deformation and stiffness.
    """)

    st.subheader("7. Why does the analysis depend on 2D or 3D?")

    st.write("""
    This is one of the most important ideas in the project.

    In the 3D vertical-support model, we can use three
    independent equations:

    1. Vertical force equilibrium.
    2. Moment equilibrium about X.
    3. Moment equilibrium about Y.

    In the 2D side-view model, the horizontal force equation
    does not provide another independent equation for the
    vertical wheel reactions.

    Therefore, the side-view model has only two useful
    independent equations for these unknown reactions.
    """)

    st.subheader("8. Current Model Summary")

    st.write(f"""
    Current number of supports: **{N}**

    Current aircraft weight: **{W:,.2f} N**

    Current CG position: **{xg:.2f} m**

    Current support spacing: **{a:.2f} m**

    Current tail position: **{b:.2f} m**

    Current matrix rank: **{result['rank']}**

    Current degree of indeterminacy: **{result['degree']}**
    """)

    st.divider()

    st.subheader("9. Engineering Assumptions")

    st.info("""
    This application assumes:

    - The aircraft is a rigid body.
    - The aircraft is in static equilibrium.
    - All wheel reactions are vertical.
    - The ground is level.
    - The aircraft weight acts at the center of gravity.
    - The wheels remain in contact with the ground.

    These assumptions define the mathematical model.
    A real landing gear system may require more advanced
    structural and dynamic analysis.
    """)


# ============================================================
# 10. FOOTER
# ============================================================

st.markdown("""
<hr>
<div style="text-align:center; color:#64748B; padding:15px;">
<b>Aircraft Landing Gear Solver</b><br>
Engineering Statics | Mechanical Engineering<br>
Textbook Problem C5-3
</div>
""", unsafe_allow_html=True)
