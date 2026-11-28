import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import csv
import io

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Aircraft Landing Gear Solver",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ Aircraft Landing Gear Reaction Solver")
st.subheader("Static Equilibrium Analysis | تحليل الاتزان الاستاتيكي")

st.write(
    "Calculate landing gear reactions, analyze static "
    "determinacy, and visualize aircraft support geometry."
)

st.caption(
    "حساب ردود أفعال معدات الهبوط وتحليل الاتزان "
    "الاستاتيكي وتوزيع الأحمال."
)

st.divider()

# ==========================================
# 1. INPUT PARAMETERS
# ==========================================

st.header("1. Input Parameters | بيانات الطائرة")

weight = st.number_input(
    "Total Aircraft Weight (N) | وزن الطائرة",
    min_value=0.001,
    value=1000.0,
    step=100.0,
    key="aircraft_weight"
)

wheel_count = st.selectbox(
    "Number of Support Points | عدد نقاط الارتكاز",
    [3, 4],
    key="support_count"
)

st.subheader("Center of Gravity | مركز الثقل")

cg1, cg2 = st.columns(2)

with cg1:
    xg = st.number_input(
        "CG X Coordinate (m)",
        value=2.0,
        step=0.5,
        key="cg_x"
    )

with cg2:
    yg = st.number_input(
        "CG Y Coordinate (m)",
        value=0.0,
        step=0.5,
        key="cg_y"
    )

st.divider()

# ==========================================
# 2. LANDING GEAR COORDINATES
# ==========================================

st.header("2. Landing Gear Coordinates")
st.caption("Enter the coordinates of each support point.")

default_points = [
    (0.0, 0.0),
    (4.0, -2.0),
    (4.0, 2.0),
    (5.0, 0.0)
]

points = []

for i in range(wheel_count):

    st.markdown(f"**Support Point {i+1}**")

    col1, col2 = st.columns(2)

    with col1:
        px = st.number_input(
            f"X Position - Wheel {i+1} (m)",
            value=default_points[i][0],
            key=f"wheel_x_{i}"
        )

    with col2:
        py = st.number_input(
            f"Y Position - Wheel {i+1} (m)",
            value=default_points[i][1],
            key=f"wheel_y_{i}"
        )

    points.append([px, py])

st.divider()

# ==========================================
# 3. SOLVE BUTTON
# ==========================================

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

# ==========================================
# 4. DISPLAY SOLVED RESULTS
# ==========================================

if st.session_state.get("has_solved", False):

    data = st.session_state["solved_data"]

    # Use saved values so results remain unchanged
    # until the user presses SOLVE again.

    weight = data["weight"]
    wheel_count = data["wheel_count"]
    xg = data["xg"]
    yg = data["yg"]
    positions = np.array(data["points"], dtype=float)

    st.divider()

    # ======================================
    # EQUILIBRIUM MATRIX
    # ======================================

    st.header("3. Analysis Results | نتائج التحليل")

    A = np.array([
        np.ones(wheel_count),
        positions[:, 0],
        positions[:, 1]
    ], dtype=float)

    b = np.array([
        weight,
        weight * xg,
        weight * yg
    ], dtype=float)

    matrix_rank = np.linalg.matrix_rank(A)

    unknowns = wheel_count
    independent_equations = matrix_rank
    degree_of_indeterminacy = unknowns - matrix_rank

    st.subheader("Equilibrium Matrix | مصفوفة الاتزان")

    st.latex(r"\sum R_i = W")

    st.latex(r"\sum x_i R_i = Wx_G")

    st.latex(r"\sum y_i R_i = Wy_G")

    st.write("Equilibrium Matrix (A):")
    st.code(np.array2string(A, precision=3))

    st.write("Right-Hand Side Vector (b):")
    st.code(np.array2string(b, precision=3))

    m1, m2, m3 = st.columns(3)

    m1.metric("Unknown Reactions", unknowns)
    m2.metric("Independent Equations", independent_equations)
    m3.metric("Matrix Rank", matrix_rank)

    # ======================================
    # STATIC DETERMINACY
    # ======================================

    st.header("4. Static Determinacy")

    reactions = None
    solution_exists = False

    unique_positions = np.unique(positions, axis=0)
    duplicate_points = len(unique_positions) != wheel_count

    if duplicate_points:

        st.error(
            "Duplicate support coordinates detected. "
            "Each support must have a different position."
        )

        st.caption(
            "تم اكتشاف نقاط ارتكاز متطابقة في الإحداثيات."
        )

    elif matrix_rank < 3:

        st.error(
            "INSUFFICIENT INDEPENDENT EQUILIBRIUM EQUATIONS"
        )

        st.warning(
            "The support geometry does not provide three "
            "independent equilibrium equations. "
            "A unique solution cannot be determined."
        )

        st.caption(
            "هندسة نقاط الارتكاز لا توفر ثلاث معادلات مستقلة، "
            "ولا يمكن إيجاد حل وحيد."
        )

    elif wheel_count > matrix_rank:

        st.warning("STATICALLY INDETERMINATE SYSTEM")

        st.write(
            "There are more unknown reactions than independent "
            "equilibrium equations."
        )

        st.caption(
            "النظام غير محدد استاتيكيًا؛ عدد المجاهيل أكبر "
            "من عدد معادلات الاتزان المستقلة."
        )

        st.latex(
            r"Degree\ of\ Indeterminacy = Unknowns - Rank"
        )

        st.latex(
            rf"= {unknowns} - {matrix_rank} = "
            rf"{degree_of_indeterminacy}"
        )

        st.info(
            "Additional compatibility equations and structural "
            "stiffness information are required."
        )

        st.caption(
            "نحتاج إلى معادلات توافق التشوه ومعلومات الصلابة "
            "لحساب ردود الأفعال الفردية."
        )

    else:

        reactions = np.linalg.solve(A, b)
        solution_exists = True

        st.success("STATICALLY DETERMINATE SYSTEM")

        st.write(
            "The system has a unique solution using "
            "three independent equilibrium equations."
        )

        st.caption(
            "النظام محدد استاتيكيًا وله حل وحيد."
        )

        st.latex(
            r"Degree\ of\ Indeterminacy = 3 - 3 = 0"
        )

    # ======================================
    # REACTION FORCES
    # ======================================

    if solution_exists:

        st.header("5. Reaction Forces | ردود الأفعال")

        reaction_data = []

        for i, reaction in enumerate(reactions):

            percentage = reaction / weight * 100

            if reaction < -0.001:
                status = "Negative Reaction"
            elif abs(reaction) <= 0.001:
                status = "Zero Load"
            else:
                status = "Compression"

            reaction_data.append({
                "Support": f"Wheel {i+1}",
                "X (m)": round(float(positions[i, 0]), 3),
                "Y (m)": round(float(positions[i, 1]), 3),
                "Reaction (N)": round(float(reaction), 2),
                "Load (%)": round(float(percentage), 2),
                "Status": status
            })

        st.dataframe(
            reaction_data,
            use_container_width=True,
            hide_index=True
        )

        cols = st.columns(wheel_count)

        for i, reaction in enumerate(reactions):

            cols[i].metric(
                f"Wheel {i+1}",
                f"{reaction:.2f} N",
                f"{reaction / weight * 100:.2f}%"
            )

        # ==================================
        # EQUILIBRIUM VERIFICATION
        # ==================================

        st.header("6. Equilibrium Verification")

        check = A @ reactions - b

        calculated_force = np.sum(reactions)

        calculated_x_moment = np.sum(
            positions[:, 0] * reactions
        )

        calculated_y_moment = np.sum(
            positions[:, 1] * reactions
        )

        v1, v2 = st.columns(2)

        with v1:

            st.subheader("Force Balance")

            st.latex(r"\sum R_i = W")

            st.write(
                f"Calculated reactions: {calculated_force:.4f} N"
            )

            st.write(
                f"Aircraft weight: {weight:.4f} N"
            )

            st.write(
                f"Force residual: {check[0]:.8f} N"
            )

        with v2:

            st.subheader("Moment Balance")

            st.latex(r"\sum x_i R_i = Wx_G")

            st.write(
                f"X moment: {calculated_x_moment:.4f} N.m"
            )

            st.latex(r"\sum y_i R_i = Wy_G")

            st.write(
                f"Y moment: {calculated_y_moment:.4f} N.m"
            )

        if np.allclose(check, 0, atol=1e-6):

            st.success("All equilibrium equations are satisfied.")

            st.success("تحققت جميع معادلات الاتزان.")

        else:

            st.warning("A numerical equilibrium error was detected.")

        # ==================================
        # ENGINEERING INTERPRETATION
        # ==================================

        st.header("7. Engineering Interpretation")

        st.markdown("**English:**")

        st.write(
            "The aircraft is in static equilibrium when "
            "the sum of vertical forces and the moments "
            "about the reference axes are balanced."
        )

        st.markdown("**العربية:**")

        st.write(
            "تكون الطائرة في حالة اتزان استاتيكي عندما "
            "يتزن مجموع القوى الرأسية ومجموع العزوم "
            "حول محاور المرجع."
        )

        st.subheader("Load Distribution | توزيع الأحمال")

        for i, reaction in enumerate(reactions):

            percentage = reaction / weight * 100

            st.write(
                f"Wheel {i+1}: carries {percentage:.2f}% "
                "of the total aircraft weight."
            )

            st.caption(
                f"العجلة {i+1} تتحمل {percentage:.2f}% "
                "من وزن الطائرة."
            )

            if reaction < -0.001:

                st.warning(
                    f"Wheel {i+1} has a negative reaction. "
                    "This may indicate loss of contact."
                )

                st.caption(
                    "رد الفعل السالب قد يشير إلى فقدان التلامس."
                )

            elif abs(reaction) <= 0.001:

                st.info(
                    f"Wheel {i+1} carries approximately zero load."
                )

            else:

                st.write(
                    "This support contributes to balancing "
                    "the aircraft according to its position."
                )

        st.divider()

        # ==================================
        # CSV REPORT
        # ==================================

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
        writer.writerow(["Aircraft Weight (N)", weight])
        writer.writerow(["CG X (m)", xg])
        writer.writerow(["CG Y (m)", yg])
        writer.writerow(["Matrix Rank", matrix_rank])
        writer.writerow(["Number of Unknowns", unknowns])

        st.download_button(
            label="Download Results as CSV",
            data=csv_buffer.getvalue(),
            file_name="landing_gear_analysis.csv",
            mime="text/csv",
            type="primary"
        )

    else:

        st.info(
            "Individual reaction values cannot be calculated "
            "because a unique solution is not available."
        )

    st.divider()

    # ======================================
    # 9. CARTESIAN POSITION DIAGRAM
    # ======================================

    st.header("9. Cartesian Position Diagram")

    st.caption(
        "مواقع نقاط الارتكاز ومركز الثقل على المستوى الديكارتي."
    )

    fig1, ax1 = plt.subplots(figsize=(10, 7))

    ax1.scatter(
        positions[:, 0],
        positions[:, 1],
        color="blue",
        s=150,
        label="Landing Gear Supports",
        zorder=5
    )

    ax1.scatter(
        xg,
        yg,
        color="red",
        marker="*",
        s=350,
        label="Center of Gravity",
        zorder=6
    )

    for i, (x, y) in enumerate(positions):

        ax1.annotate(
            f"Wheel {i+1}\n({x:.2f}, {y:.2f})",
            (x, y),
            xytext=(8, 12),
            textcoords="offset points"
        )

    ax1.annotate(
        f"CG ({xg:.2f}, {yg:.2f})",
        (xg, yg),
        xytext=(10, -20),
        textcoords="offset points",
        color="red"
    )

    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.axvline(0, color="black", linewidth=0.8)

    ax1.set_xlabel("X Position (m)")
    ax1.set_ylabel("Y Position (m)")
    ax1.set_title("Landing Gear Cartesian Coordinates")

    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()
    ax1.set_aspect("equal", adjustable="datalim")

    st.pyplot(fig1)
    plt.close(fig1)

    st.divider()

    # ======================================
    # 10. FREE BODY DIAGRAM
    # ======================================

    st.header("10. Professional Free Body Diagram")

    fig2, ax2 = plt.subplots(figsize=(10, 7))

    span = max(
        np.ptp(positions[:, 0]),
        np.ptp(positions[:, 1]),
        1.0
    )

    center = np.mean(positions, axis=0)

    angles = np.arctan2(
        positions[:, 1] - center[1],
        positions[:, 0] - center[0]
    )

    order = np.argsort(angles)
    ordered = positions[order]
    closed = np.vstack([ordered, ordered[0]])

    ax2.plot(
        closed[:, 0],
        closed[:, 1],
        linestyle="--",
        color="gray",
        linewidth=2,
        label="Landing Gear Structure"
    )

    ax2.scatter(
        positions[:, 0],
        positions[:, 1],
        marker="^",
        s=220,
        color="black",
        label="Support Points",
        zorder=5
    )

    for i in range(wheel_count):

        x, y = positions[i]

        ax2.text(
            x,
            y - 0.06 * span,
            f"Wheel {i+1}",
            ha="center",
            fontsize=9
        )

        if solution_exists:

            R = reactions[i]

            arrow_length = (
                0.30 * span * abs(R) / max(abs(weight), 1)
            )

            direction = 1 if R >= 0 else -1

            ax2.annotate(
                "",
                xy=(x, y + direction * arrow_length),
                xytext=(x, y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="blue",
                    lw=2.5
                )
            )

            ax2.text(
                x + 0.04 * span,
                y + direction * (arrow_length + 0.04 * span),
                f"R{i+1} = {R:.1f} N",
                color="blue",
                fontsize=9,
                fontweight="bold"
            )

        else:

            ax2.annotate(
                "",
                xy=(x, y + 0.20 * span),
                xytext=(x, y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="blue",
                    lw=2.5
                )
            )

            ax2.text(
                x + 0.04 * span,
                y + 0.22 * span,
                f"R{i+1} (Unknown)",
                color="blue",
                fontsize=9
            )

    # Center of gravity

    ax2.scatter(
        xg,
        yg,
        color="red",
        marker="*",
        s=350,
        label="Center of Gravity",
        zorder=6
    )

    # Weight force

    ax2.annotate(
        "",
        xy=(xg, yg - 0.32 * span),
        xytext=(xg, yg),
        arrowprops=dict(
            arrowstyle="-|>",
            color="red",
            lw=3
        )
    )

    ax2.text(
        xg + 0.04 * span,
        yg - 0.36 * span,
        f"W = {weight:.1f} N",
        color="red",
        fontsize=11,
        fontweight="bold"
    )

    ax2.set_title(
        "Aircraft Landing Gear - Free Body Diagram",
        fontsize=14,
        fontweight="bold",
        pad=18
    )

    ax2.set_xlabel("X Position (m)")
    ax2.set_ylabel("Y Position (m)")

    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="best")
    ax2.set_aspect("equal", adjustable="datalim")

    ax2.set_xlim(
        positions[:, 0].min() - 0.5 * span,
        positions[:, 0].max() + 0.5 * span
    )

    ax2.set_ylim(
        min(positions[:, 1].min(), yg) - 0.6 * span,
        max(positions[:, 1].max(), yg) + 0.6 * span
    )

    st.pyplot(fig2)
    plt.close(fig2)

    st.caption(
        "Force arrows are schematic and are not drawn to scale. "
        "Unknown reactions are shown schematically."
    )

    st.divider()

    # ======================================
    # 11. ENGINEERING THEORY
    # ======================================

    st.header("11. Engineering Theory | النظرية الهندسية")

    st.subheader("Static Equilibrium Conditions")

    st.write(
        "For an aircraft under vertical loading, "
        "the equilibrium conditions are:"
    )

    st.caption(
        "بالنسبة للطائرة تحت تأثير الأحمال الرأسية، "
        "تكون شروط الاتزان:"
    )

    st.latex(r"\sum F_z = 0")

    st.latex(r"\sum M_x = 0")

    st.latex(r"\sum M_y = 0")

    st.subheader("Static Determinacy")

    st.write(
        "A system is statically determinate when the number "
        "of unknown reactions equals the number of independent "
        "equilibrium equations and the equilibrium matrix "
        "has full rank."
    )

    st.caption(
        "يكون النظام محددًا استاتيكيًا عندما يتساوى عدد "
        "المجاهيل مع عدد معادلات الاتزان المستقلة."
    )

    st.latex(
        r"Degree\ of\ Indeterminacy = "
        r"Number\ of\ Unknowns - Matrix\ Rank"
    )

    st.info(
        "This application uses a vertical-reaction model. "
        "It does not calculate structural deformation or "
        "support stiffness."
    )

    st.caption(
        "يعتمد التطبيق نموذج ردود الأفعال الرأسية فقط، "
        "ولا يحسب التشوهات أو صلابة نقاط الارتكاز."
    )

else:

    st.info(
        "Enter the aircraft parameters and support coordinates, "
        "then press SOLVE to perform the analysis."
    )

    st.caption(
        "أدخلي بيانات الطائرة وإحداثيات نقاط الارتكاز، "
        "ثم اضغطي SOLVE لبدء التحليل."
    )

st.divider()

st.caption(
    "Aircraft Landing Gear Reaction Solver | "
    "Engineering Static Equilibrium Project"
)
