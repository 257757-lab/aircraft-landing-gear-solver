import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import csv
import io

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Aircraft Landing Gear Solver",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# PROFESSIONAL STYLE
# =====================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FA;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }

    h1, h2, h3 {
        color: #183B56;
    }

    .hero {
        background: linear-gradient(120deg, #183B56, #276678);
        padding: 28px;
        border-radius: 16px;
        color: white;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: white;
        font-size: 2.1rem;
        margin-bottom: 8px;
    }

    .hero p {
        color: #E5EEF4;
        margin-bottom: 0;
    }

    .section-card {
        background: white;
        border: 1px solid #E1E8EF;
        border-radius: 13px;
        padding: 18px;
        margin-bottom: 15px;
    }

    .small-note {
        color: #64748B;
        font-size: 0.9rem;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E1E8EF;
        padding: 13px;
        border-radius: 12px;
    }

    div.stButton > button {
        border-radius: 10px;
        font-weight: 700;
        min-height: 45px;
    }

    div[data-testid="stDownloadButton"] button {
        border-radius: 10px;
        font-weight: 600;
    }

    [data-testid="stSidebar"] {
        background-color: #EAF0F5;
    }

    hr {
        border-color: #DCE4EC;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def make_fbd_2d(positions, cg, weight, reactions=None):
    """Draw the general XY support diagram."""

    fig, ax = plt.subplots(figsize=(9, 6))

    span = max(
        np.ptp(positions[:, 0]),
        np.ptp(positions[:, 1]),
        1.0
    )

    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        color="#276678",
        s=170,
        marker="^",
        label="Support Points",
        zorder=5
    )

    ax.scatter(
        cg[0],
        cg[1],
        color="#D1495B",
        marker="*",
        s=350,
        label="Center of Gravity",
        zorder=6
    )

    for i, (x, y) in enumerate(positions):

        ax.annotate(
            f"Support {i+1}",
            (x, y),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=9
        )

        if reactions is None:
            length = 0.18 * span
            color = "#276678"
            direction = 1
            label = f"R{i+1} (Unknown)"
        else:
            reaction = reactions[i]
            length = (
                0.25 * span *
                abs(reaction) / max(abs(weight), 1)
            )
            direction = 1 if reaction >= 0 else -1
            color = "#276678" if reaction >= 0 else "#D1495B"
            label = f"R{i+1} = {reaction:.1f} N"

        ax.annotate(
            "",
            xy=(x, y + direction * length),
            xytext=(x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=2
            )
        )

        ax.text(
            x + 0.04 * span,
            y + direction * (length + 0.04 * span),
            label,
            color=color,
            fontsize=8
        )

    ax.annotate(
        "",
        xy=(cg[0], cg[1] - 0.25 * span),
        xytext=(cg[0], cg[1]),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#D1495B",
            lw=2.8
        )
    )

    ax.text(
        cg[0] + 0.04 * span,
        cg[1] - 0.30 * span,
        f"W = {weight:.1f} N",
        color="#D1495B",
        fontsize=10,
        fontweight="bold"
    )

    ax.set_title(
        "Landing Gear - Free Body Diagram",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")

    ax.axhline(0, color="gray", linewidth=0.7)
    ax.axvline(0, color="gray", linewidth=0.7)

    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()
    ax.set_aspect("equal", adjustable="datalim")

    fig.tight_layout()

    return fig


def make_cartesian_plot(positions, cg):

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        color="#276678",
        s=150,
        label="Landing Gear Supports"
    )

    ax.scatter(
        cg[0],
        cg[1],
        color="#D1495B",
        marker="*",
        s=350,
        label="Center of Gravity"
    )

    for i, (x, y) in enumerate(positions):

        ax.annotate(
            f"Wheel {i+1}\n({x:.2f}, {y:.2f})",
            (x, y),
            xytext=(8, 10),
            textcoords="offset points"
        )

    ax.annotate(
        f"CG ({cg[0]:.2f}, {cg[1]:.2f})",
        cg,
        xytext=(10, -20),
        textcoords="offset points",
        color="#D1495B"
    )

    ax.axhline(0, color="black", linewidth=0.7)
    ax.axvline(0, color="black", linewidth=0.7)

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_title("Cartesian Position Diagram")

    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    ax.set_aspect("equal", adjustable="datalim")

    fig.tight_layout()

    return fig


def make_side_view_fbd(weight, a, b, cg_x):

    fig, ax = plt.subplots(figsize=(11, 5))

    # Fuselage
    fuselage = Polygon(
        [
            (-0.5, 0.15),
            (b + 0.4, 0.15),
            (b + 0.8, 0.35),
            (-0.3, 0.35)
        ],
        closed=True,
        facecolor="#DCE7EF",
        edgecolor="#183B56",
        linewidth=2
    )

    ax.add_patch(fuselage)

    nose = 0.0
    main = a
    tail = b

    # Wheel circles
    wheel_radius = 0.12

    for x in [nose, main, tail]:

        wheel = Circle(
            (x, -0.10),
            wheel_radius,
            facecolor="#64748B",
            edgecolor="#183B56",
            linewidth=1.5
        )

        ax.add_patch(wheel)

    # Reaction arrows
    support_data = [
        (nose, r"$R_N$", "Nose wheel"),
        (main, r"$R_M$", "Two main wheels\n(overlap in side view)"),
        (tail, r"$R_T$", "Additional tail wheel")
    ]

    for x, symbol, label in support_data:

        ax.annotate(
            "",
            xy=(x, 1.15),
            xytext=(x, 0.05),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#276678",
                linewidth=2.5
            )
        )

        ax.text(
            x,
            1.25,
            symbol,
            ha="center",
            color="#276678",
            fontsize=13,
            fontweight="bold"
        )

        ax.text(
            x,
            -0.42,
            label,
            ha="center",
            fontsize=8
        )

    # CG and weight
    ax.scatter(
        cg_x,
        0.27,
        marker="*",
        color="#D1495B",
        s=220,
        zorder=5
    )

    ax.text(
        cg_x,
        0.52,
        "CG",
        ha="center",
        color="#D1495B",
        fontweight="bold"
    )

    ax.annotate(
        "",
        xy=(cg_x, -1.35),
        xytext=(cg_x, 0.22),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#D1495B",
            linewidth=3
        )
    )

    ax.text(
        cg_x + 0.12,
        -1.28,
        f"W = {weight:.1f} N",
        color="#D1495B",
        fontweight="bold"
    )

    # Dimensions
    ax.annotate(
        "",
        xy=(main, -0.75),
        xytext=(nose, -0.75),
        arrowprops=dict(
            arrowstyle="<->",
            color="gray"
        )
    )

    ax.text(
        main / 2,
        -0.95,
        f"a = {a:.2f} m",
        ha="center"
    )

    ax.annotate(
        "",
        xy=(tail, -0.75),
        xytext=(nose, -0.75),
        arrowprops=dict(
            arrowstyle="<->",
            color="gray"
        )
    )

    ax.text(
        tail / 2,
        -1.15,
        f"b = {b:.2f} m",
        ha="center"
    )

    ax.set_title(
        "Aircraft - Four Physical Wheels (Side View)",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Longitudinal Position (m)")
    ax.set_yticks([])

    ax.set_xlim(-0.8, b + 1.0)
    ax.set_ylim(-1.65, 1.65)

    ax.grid(axis="x", linestyle=":", alpha=0.4)

    for side in ["left", "right", "top"]:
        ax.spines[side].set_visible(False)

    fig.tight_layout()

    return fig


# =====================================================
# HERO HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>✈️ Aircraft Landing Gear Reaction Solver</h1>
    <p>Static Equilibrium Analysis | تحليل الاتزان الاستاتيكي</p>
    <p>Engineering Mechanics - Statics</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "An interactive engineering application for analyzing "
    "aircraft landing gear reactions, equilibrium equations, "
    "and static determinacy."
)

st.caption(
    "تطبيق هندسي تفاعلي لتحليل ردود أفعال عجلات الطائرة، "
    "ومعادلات الاتزان، والتحديد الاستاتيكي."
)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("✈️ Navigation")

    st.markdown("**Aircraft Landing Gear Solver**")

    st.caption("Engineering Static Equilibrium Project")

    st.divider()

    st.markdown("""
    **Project Features**

    - Input Parameters
    - Equilibrium Matrix
    - Reaction Forces
    - Static Determinacy
    - Free Body Diagrams
    - CSV Report
    - Textbook Problem C5-3
    """)

    st.divider()

    st.caption("Developed for Engineering Mechanics - Statics")

# =====================================================
# MAIN TABS
# =====================================================

tab1, tab2, tab3 = st.tabs([
    "✈️ Landing Gear Solver",
    "📘 Textbook Problem C5-3",
    "📚 Engineering Theory"
])

# =====================================================
# TAB 1 - MAIN SOLVER
# =====================================================

with tab1:

    st.header("1. Input Parameters | بيانات الطائرة")

    left, right = st.columns(2)

    with left:

        weight = st.number_input(
            "Total Aircraft Weight (N)",
            min_value=0.001,
            value=1000.0,
            step=100.0,
            key="aircraft_weight"
        )

        wheel_count = st.selectbox(
            "Number of Support Points",
            [3, 4],
            key="support_count"
        )

    with right:

        xg = st.number_input(
            "CG X Coordinate (m)",
            value=2.0,
            step=0.5,
            key="cg_x"
        )

        yg = st.number_input(
            "CG Y Coordinate (m)",
            value=0.0,
            step=0.5,
            key="cg_y"
        )

    st.divider()

    st.header("2. Landing Gear Coordinates")

    st.caption(
        "Enter the coordinates of each support point."
    )

    default_points = [
        (0.0, 0.0),
        (4.0, -2.0),
        (4.0, 2.0),
        (5.0, 0.0)
    ]

    points = []

    for i in range(wheel_count):

        st.markdown(f"**Support Point {i+1}**")

        c1, c2 = st.columns(2)

        with c1:

            px = st.number_input(
                f"X Position - Wheel {i+1} (m)",
                value=default_points[i][0],
                key=f"wheel_x_{i}"
            )

        with c2:

            py = st.number_input(
                f"Y Position - Wheel {i+1} (m)",
                value=default_points[i][1],
                key=f"wheel_y_{i}"
            )

        points.append([px, py])

    st.divider()

    solve_clicked = st.button(
        "✈️ SOLVE",
        type="primary",
        use_container_width=True
    )

    if solve_clicked:

        st.session_state["solved_data"] = {
            "weight": weight,
            "wheel_count": wheel_count,
            "xg": xg,
            "yg": yg,
            "points": [p.copy() for p in points]
        }

        st.session_state["has_solved"] = True

    # ---------------------------------------------
    # RESULTS
    # ---------------------------------------------

    if st.session_state.get("has_solved", False):

        data = st.session_state["solved_data"]

        W = data["weight"]
        n = data["wheel_count"]
        cg = np.array([data["xg"], data["yg"]])
        positions = np.array(data["points"], dtype=float)

        st.divider()

        st.header("3. Analysis Results | نتائج التحليل")

        A = np.array([
            np.ones(n),
            positions[:, 0],
            positions[:, 1]
        ], dtype=float)

        b_vector = np.array([
            W,
            W * cg[0],
            W * cg[1]
        ], dtype=float)

        rank = np.linalg.matrix_rank(A)

        unknowns = n
        indeterminacy = unknowns - rank

        duplicate_points = (
            len(np.unique(positions, axis=0)) != n
        )

        st.subheader("Equilibrium Equations")

        st.latex(r"\sum R_i = W")

        st.latex(r"\sum x_iR_i = Wx_G")

        st.latex(r"\sum y_iR_i = Wy_G")

        st.write("Equilibrium Matrix (A):")

        st.code(np.array2string(A, precision=3))

        st.write("Right-Hand Side Vector (b):")

        st.code(np.array2string(b_vector, precision=3))

        m1, m2, m3 = st.columns(3)

        m1.metric("Unknown Reactions", unknowns)
        m2.metric("Matrix Rank", rank)
        m3.metric("Indeterminacy Degree", indeterminacy)

        # -----------------------------------------
        # CLASSIFICATION
        # -----------------------------------------

        st.header("4. Static Determinacy")

        reactions = None
        solution_exists = False

        if duplicate_points:

            st.error(
                "Duplicate support coordinates detected."
            )

            st.caption(
                "توجد نقاط ارتكاز متطابقة. "
                "يجب أن تكون إحداثيات نقاط الارتكاز مختلفة."
            )

        elif rank < 3:

            st.error(
                "INSUFFICIENT INDEPENDENT EQUATIONS"
            )

            st.warning(
                "The support geometry does not provide "
                "three independent equilibrium equations."
            )

            st.caption(
                "هندسة نقاط الارتكاز لا توفر ثلاث معادلات مستقلة."
            )

        elif n > rank:

            st.warning(
                "STATICALLY INDETERMINATE SYSTEM"
            )

            st.write(
                "There are more unknown reactions than "
                "independent equilibrium equations."
            )

            st.latex(
                rf"{unknowns}-{rank}={indeterminacy}"
            )

            st.info(
                "Additional compatibility equations and "
                "support stiffness information are required."
            )

            st.caption(
                "يلزم توفر معلومات عن التشوه وصلابة نقاط الارتكاز "
                "لحساب ردود الأفعال الفردية."
            )

        else:

            reactions = np.linalg.solve(A, b_vector)

            solution_exists = True

            st.success(
                "STATICALLY DETERMINATE SYSTEM"
            )

            st.write(
                "The system has a unique solution."
            )

            st.caption(
                "النظام محدد استاتيكيًا وله حل وحيد."
            )

            st.latex(
                r"Degree\ of\ Indeterminacy=3-3=0"
            )

            # Negative reaction warning
            if np.any(reactions < -1e-6):

                st.warning(
                    "One or more reactions are negative. "
                    "This means the assumed all-contact support "
                    "condition is physically infeasible for "
                    "compression-only supports."
                )

                st.caption(
                    "ظهور رد فعل سالب يعني أن افتراض بقاء "
                    "جميع العجلات على الأرض قد لا يكون ممكنًا."
                )

        # -----------------------------------------
        # REACTION TABLE
        # -----------------------------------------

        if solution_exists:

            st.header("5. Reaction Forces | ردود الأفعال")

            reaction_data = []

            for i, R in enumerate(reactions):

                percentage = R / W * 100

                if R < -1e-6:
                    status = "Negative - Check Contact"
                elif abs(R) <= 1e-6:
                    status = "Zero Load"
                else:
                    status = "Compression"

                reaction_data.append({
                    "Support": f"Wheel {i+1}",
                    "X (m)": round(float(positions[i, 0]), 3),
                    "Y (m)": round(float(positions[i, 1]), 3),
                    "Reaction (N)": round(float(R), 3),
                    "Load (%)": round(float(percentage), 3),
                    "Status": status
                })

            st.dataframe(
                reaction_data,
                use_container_width=True,
                hide_index=True
            )

            metric_cols = st.columns(n)

            for i, R in enumerate(reactions):

                metric_cols[i].metric(
                    f"Wheel {i+1}",
                    f"{R:.2f} N",
                    f"{R / W * 100:.2f}%"
                )

            # -------------------------------------
            # EQUILIBRIUM VERIFICATION
            # -------------------------------------

            st.header("6. Equilibrium Verification")

            check = A @ reactions - b_vector

            force_residual = check[0]
            x_moment_residual = check[1]
            y_moment_residual = check[2]

            v1, v2, v3 = st.columns(3)

            v1.metric(
                "Force Residual",
                f"{force_residual:.6f}"
            )

            v2.metric(
                "X Moment Residual",
                f"{x_moment_residual:.6f}"
            )

            v3.metric(
                "Y Moment Residual",
                f"{y_moment_residual:.6f}"
            )

            if np.allclose(check, 0, atol=1e-6):

                st.success(
                    "All equilibrium equations are satisfied."
                )

            else:

                st.warning(
                    "Numerical equilibrium error detected."
                )

            # -------------------------------------
            # ENGINEERING INTERPRETATION
            # -------------------------------------

            st.header("7. Engineering Interpretation")

            st.markdown("**English**")

            st.write(
                "The aircraft is in static equilibrium when "
                "the sum of vertical forces and the moments "
                "about the reference axes are balanced."
            )

            st.markdown("**العربية**")

            st.write(
                "تكون الطائرة في حالة اتزان استاتيكي عندما "
                "يتزن مجموع القوى الرأسية والعزوم حول المحاور."
            )

            st.subheader("Load Distribution")

            for i, R in enumerate(reactions):

                percentage = R / W * 100

                st.write(
                    f"Wheel {i+1}: {percentage:.2f}% "
                    "of the total aircraft weight."
                )

                st.caption(
                    f"العجلة {i+1} تتحمل {percentage:.2f}% "
                    "من وزن الطائرة."
                )

            # -------------------------------------
            # CSV REPORT
            # -------------------------------------

            st.header("8. Download Analysis Report")

            csv_buffer = io.StringIO()

            writer = csv.writer(csv_buffer)

            writer.writerow([
                "Support",
                "X Position (m)",
                "Y Position (m)",
                "Reaction (N)",
                "Load Percentage (%)",
                "Status"
            ])

            for row in reaction_data:

                writer.writerow([
                    row["Support"],
                    row["X (m)"],
                    row["Y (m)"],
                    row["Reaction (N)"],
                    row["Load (%)"],
                    row["Status"]
                ])

            writer.writerow([])
            writer.writerow(["Aircraft Weight (N)", W])
            writer.writerow(["CG X (m)", cg[0]])
            writer.writerow(["CG Y (m)", cg[1]])
            writer.writerow(["Matrix Rank", rank])
            writer.writerow(["Unknowns", unknowns])

            st.download_button(
                "📥 Download Results as CSV",
                data=csv_buffer.getvalue(),
                file_name="aircraft_landing_gear_report.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True
            )

        else:

            st.info(
                "Individual reaction values cannot be calculated "
                "because a unique solution is not available."
            )

        # -----------------------------------------
        # DIAGRAMS
        # -----------------------------------------

        st.divider()

        st.header("9. Cartesian Position Diagram")

        fig = make_cartesian_plot(positions, cg)

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        st.divider()

        st.header("10. Free Body Diagram")

        fig = make_fbd_2d(
            positions,
            cg,
            W,
            reactions
        )

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        st.caption(
            "Force arrows are schematic and not drawn to scale."
        )

    else:

        st.info(
            "Enter the aircraft parameters and support "
            "coordinates, then press SOLVE."
        )

        st.caption(
            "أدخلي بيانات الطائرة وإحداثيات نقاط الارتكاز، "
            "ثم اضغطي SOLVE."
        )


# =====================================================
# TAB 2 - TEXTBOOK PROBLEM C5-3
# =====================================================

with tab2:

    st.header("Textbook Problem C5-3")

    st.subheader(
        "Four-Wheel Aircraft - Side View (2D)"
    )

    st.markdown("""
    **Problem statement:**

    Like all aircraft, this jet plane rests on three wheels.
    Why not use an additional wheel at the tail for better
    support? If there was a fourth tail wheel, draw a free-body
    diagram of the plane from a side (2D) view, and show why
    one would not be able to determine all the wheel reactions
    using the equations of equilibrium.
    """)

    st.caption(
        "السؤال يطلب تفسير عدم إضافة عجلة عند الذيل، "
        "ثم تحليل الطائرة بعد إضافة هذه العجلة باستخدام "
        "مخطط جسم حر جانبي."
    )

    st.divider()

    st.header("1. Analysis Parameters")

    p1, p2, p3 = st.columns(3)

    with p1:

        side_weight = st.number_input(
            "Aircraft Weight (N)",
            min_value=0.001,
            value=1000.0,
            step=100.0,
            key="side_weight"
        )

    with p2:

        main_distance = st.number_input(
            "Main Gear Distance a (m)",
            min_value=0.1,
            value=4.0,
            step=0.5,
            key="side_main_distance"
        )

    with p3:

        tail_distance = st.number_input(
            "Tail Wheel Distance b (m)",
            min_value=0.2,
            value=6.0,
            step=0.5,
            key="side_tail_distance"
        )

    cg_distance = st.number_input(
        "CG Distance from Nose Wheel (m)",
        min_value=0.0,
        value=2.5,
        step=0.5,
        key="side_cg_distance"
    )

    st.caption(
        "The distances are measured horizontally from the nose wheel."
    )

    if tail_distance <= main_distance:

        st.error(
            "The tail wheel must be farther from the nose "
            "than the main landing gear."
        )

    elif main_distance <= 0:

        st.error(
            "Main landing gear distance must be positive."
        )

    else:

        # -----------------------------------------
        # MATHEMATICAL MODEL
        # -----------------------------------------

        # Unknowns:
        # RN = Nose reaction
        # RM = Resultant reaction of the two main wheels
        # RT = Tail reaction

        A_side = np.array([
            [1.0, 1.0, 1.0],
            [0.0, main_distance, tail_distance]
        ])

        b_side = np.array([
            side_weight,
            side_weight * cg_distance
        ])

        side_rank = np.linalg.matrix_rank(A_side)

        side_unknowns = 3

        side_indeterminacy = (
            side_unknowns - side_rank
        )

        # -----------------------------------------
        # FREE BODY DIAGRAM
        # -----------------------------------------

        st.header("2. Free Body Diagram")

        st.write(
            "The two main wheels are represented by "
            "one resultant reaction in the side view."
        )

        st.caption(
            "تظهر العجلتان الرئيسيتان متداخلتين في المنظر الجانبي، "
            "لذلك نمثلهما بمحصلّة رد فعل واحدة."
        )

        fig = make_side_view_fbd(
            side_weight,
            main_distance,
            tail_distance,
            cg_distance
        )

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        st.caption(
            "Four physical wheels: one nose wheel, two main wheels, "
            "and one additional tail wheel."
        )

        # -----------------------------------------
        # EQUILIBRIUM EQUATIONS
        # -----------------------------------------

        st.header("3. Equilibrium Equations")

        st.markdown("**Vertical Force Equilibrium**")

        st.latex(
            r"\sum F_y=0"
        )

        st.latex(
            r"R_N+R_M+R_T-W=0"
        )

        st.markdown("**Moment Equilibrium About the Nose Wheel**")

        st.latex(
            r"\sum M_N=0"
        )

        st.latex(
            r"aR_M+bR_T-x_GW=0"
        )

        st.markdown("**Horizontal Force Equilibrium**")

        st.latex(
            r"\sum F_x=0"
        )

        st.write(
            "For this idealized vertical-loading model, "
            "there are no horizontal external forces or "
            "horizontal wheel reactions. Therefore, this "
            "equation provides no additional information "
            "about the three vertical reactions."
        )

        st.caption(
            "في هذا النموذج المثالي لا توجد قوى أفقية خارجية "
            "أو ردود أفعال أفقية، لذلك لا تضيف معادلة القوى "
            "الأفقية معلومة جديدة للمجاهيل الرأسية."
        )

        # -----------------------------------------
        # MATRIX
        # -----------------------------------------

        st.header("4. Equilibrium Matrix")

        st.write("Unknown reaction vector:")

        st.latex(
            r"\{R\}="
            r"\begin{Bmatrix}"
            r"R_N\\R_M\\R_T"
            r"\end{Bmatrix}"
        )

        st.write("Matrix equation:")

        st.latex(
            r"[A]\{R\}=\{b\}"
        )

        st.code(
            np.array2string(A_side, precision=3)
        )

        st.write("Right-hand side vector:")

        st.code(
            np.array2string(b_side, precision=3)
        )

        # -----------------------------------------
        # STATIC INDETERMINACY
        # -----------------------------------------

        st.header("5. Static Indeterminacy")

        s1, s2, s3 = st.columns(3)

        s1.metric(
            "Unknown Reactions",
            side_unknowns
        )

        s2.metric(
            "Independent Equations",
            side_rank
        )

        s3.metric(
            "Indeterminacy Degree",
            side_indeterminacy
        )

        st.warning(
            "STATICALLY INDETERMINATE TO THE FIRST DEGREE"
        )

        st.latex(
            r"
            \text{Degree of Indeterminacy}
            =3-2=1
            "
        )

        st.write(
            "There are three unknown vertical reactions, "
            "but only two independent equilibrium equations."
        )

        st.caption(
            "لدينا ثلاثة ردود أفعال رأسية مجهولة، "
            "ولكن لدينا معادلتان مستقلتان فقط."
        )

        st.info(
            "The individual wheel reactions cannot be determined "
            "using equilibrium equations alone. Additional "
            "compatibility and stiffness information is required."
        )

        st.caption(
            "لا يمكن تحديد ردود الأفعال الفردية باستخدام "
            "معادلات الاتزان وحدها. نحتاج إلى معلومات إضافية "
            "عن توافق التشوه وصلابة نظام العجلات."
        )

        # -----------------------------------------
        # WHY NOT ADD ANOTHER WHEEL?
        # -----------------------------------------

        st.header("6. Why Not Add a Tail Wheel?")

        st.markdown("""
        **Possible engineering reasons:**

        1. Additional structural weight.
        2. Increased aerodynamic drag.
        3. More manufacturing and maintenance costs.
        4. Increased mechanical complexity.
        5. More complicated load distribution between supports.
        6. The extra support creates a statically indeterminate
           system in the simplified side-view model.
        """)

        st.caption("""
        **أسباب هندسية محتملة:**

        1. زيادة وزن الطائرة.
        2. زيادة مقاومة الهواء.
        3. ارتفاع تكاليف التصنيع والصيانة.
        4. زيادة التعقيد الميكانيكي.
        5. تعقيد توزيع الأحمال بين نقاط الارتكاز.
        6. جعل النظام غير محدد استاتيكيًا في نموذج المنظر الجانبي.
        """)

        # -----------------------------------------
        # FINAL CONCLUSION
        # -----------------------------------------

        st.header("7. Final Conclusion")

        st.success(
            "Adding a fourth tail wheel produces three "
            "unknown vertical reactions in the side-view model, "
            "while only two independent equilibrium equations "
            "are available. Therefore, the system is statically "
            "indeterminate to the first degree."
        )

        st.write(
            "إضافة عجلة رابعة عند الذيل تؤدي إلى وجود ثلاثة "
            "مجاهيل لردود الأفعال الرأسية في المنظر الجانبي، "
            "بينما تتوفر معادلتان مستقلتان فقط. لذلك يصبح "
            "النظام غير محدد استاتيكيًا من الدرجة الأولى."
        )


# =====================================================
# TAB 3 - ENGINEERING THEORY
# =====================================================

with tab3:

    st.header("Engineering Theory | النظرية الهندسية")

    st.subheader("1. Static Equilibrium")

    st.write(
        "A body is in static equilibrium when the resultant "
        "force and resultant moment acting on it are zero."
    )

    st.caption(
        "يكون الجسم في حالة اتزان استاتيكي عندما تكون "
        "محصلة القوى ومحصلة العزوم المؤثرة عليه تساوي صفرًا."
    )

    st.latex(r"\sum F_x=0")

    st.latex(r"\sum F_y=0")

    st.latex(r"\sum M=0")

    st.divider()

    st.subheader("2. Three-Dimensional Vertical Support Model")

    st.write(
        "For vertical support reactions in a horizontal plane, "
        "the independent equilibrium equations are:"
    )

    st.latex(r"\sum R_i=W")

    st.latex(r"\sum x_iR_i=Wx_G")

    st.latex(r"\sum y_iR_i=Wy_G")

    st.divider()

    st.subheader("3. Static Determinacy")

    st.write(
        "A system is statically determinate when all unknown "
        "reactions can be calculated from independent "
        "equilibrium equations."
    )

    st.caption(
        "يكون النظام محددًا استاتيكيًا عندما يمكن حساب "
        "جميع ردود الأفعال من معادلات الاتزان المستقلة."
    )

    st.latex(
        r"\text{Degree of Indeterminacy}"
        r"=\text{Unknowns}-\text{Independent Equations}"
    )

    st.divider()

    st.subheader("4. Compatibility and Stiffness")

    st.write(
        "Statically indeterminate structures require additional "
        "information about deformation compatibility and "
        "support or structural stiffness."
    )

    st.caption(
        "تحتاج الأنظمة غير المحددة استاتيكيًا إلى معلومات "
        "إضافية عن توافق التشوه وصلابة المساند أو الهيكل."
    )

    st.divider()

    st.subheader("5. Engineering Applications")

    st.write("""
    - Aircraft landing gear load distribution.
    - Structural support analysis.
    - Equilibrium matrix formulation.
    - Reaction force verification.
    - Static determinacy classification.
    """)

    st.caption("""
    - توزيع الأحمال على عجلات الطائرات.
    - تحليل المساند الإنشائية.
    - صياغة مصفوفة الاتزان.
    - التحقق من ردود الأفعال.
    - تصنيف الأنظمة الاستاتيكية.
    """)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px; color:#64748B;">
        <b>Aircraft Landing Gear Reaction Solver</b><br>
        Engineering Mechanics - Statics<br>
        Static Equilibrium Analysis
    </div>
    """,
    unsafe_allow_html=True
)
