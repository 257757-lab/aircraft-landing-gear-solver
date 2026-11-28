import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Landing Gear Reaction Solver",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ Landing Gear Reaction Solver")
st.subheader("Aircraft Static Equilibrium Analysis")

st.write(
    "Calculate landing gear reactions and analyze "
    "static determinacy using equilibrium equations."
)

st.divider()

# INPUT PARAMETERS
st.header("1. Input Parameters")

weight = st.number_input(
    "Total Aircraft Weight (N)",
    min_value=1.0,
    value=1000.0,
    step=100.0
)

wheel_count = st.selectbox(
    "Number of Support Points",
    [3, 4]
)

st.write("Center of Gravity Coordinates")

c1, c2 = st.columns(2)

with c1:
    xg = st.number_input(
        "CG X Coordinate (m)",
        value=2.0,
        step=0.5
    )

with c2:
    yg = st.number_input(
        "CG Y Coordinate (m)",
        value=0.0,
        step=0.5
    )

st.divider()

# WHEEL COORDINATES
st.header("2. Landing Gear Coordinates")

default_points = [
    (0.0, 0.0),
    (4.0, -2.0),
    (4.0, 2.0),
    (5.0, 0.0)
]

points = []

for i in range(wheel_count):

    st.write(f"Support Point {i+1}")

    col1, col2 = st.columns(2)

    with col1:
        x = st.number_input(
            f"X position - Wheel {i+1} (m)",
            value=default_points[i][0],
            key=f"x_{i}"
        )

    with col2:
        y = st.number_input(
            f"Y position - Wheel {i+1} (m)",
            value=default_points[i][1],
            key=f"y_{i}"
        )

    points.append([x, y])

st.divider()

# SOLVER
if st.button("SOLVE", type="primary"):

    positions = np.array(points, dtype=float)

    # Equilibrium matrix
    A = np.array([
        np.ones(wheel_count),
        positions[:, 0],
        positions[:, 1]
    ])

    b = np.array([
        weight,
        weight * xg,
        weight * yg
    ])

    matrix_rank = np.linalg.matrix_rank(A)

    st.header("3. Analysis Results")

    st.write("Equilibrium Matrix:")

    st.code(str(A))

    st.write("Right Hand Side:")

    st.code(str(b))

    st.metric("Number of Unknown Reactions", wheel_count)

    st.metric("Independent Equilibrium Equations", matrix_rank)

    st.metric("Matrix Rank", matrix_rank)

    if matrix_rank < 3:

        st.error(
            "Insufficient independent equilibrium equations. "
            "The support geometry does not provide a unique solution."
        )

    elif wheel_count > matrix_rank:

        st.warning(
            "STATICALLY INDETERMINATE"
        )

        st.write(
            "There are more unknown reactions than independent "
            "equilibrium equations."
        )

        st.write(
            "Additional compatibility equations and stiffness "
            "information are required."
        )

    else:

        reactions = np.linalg.solve(A, b)

        st.success("STATICALLY DETERMINATE")

        st.subheader("Reaction Forces")

        for i, reaction in enumerate(reactions):
            st.write(
                f"Wheel {i+1}: {reaction:.2f} N"
            )

        # Equilibrium verification
        check = A @ reactions - b

       st.subheader("Reaction Forces | ردود الأفعال")

        reaction_data = []

        for i, reaction in enumerate(reactions):
            percentage = reaction / weight * 100

            if reaction < -0.001:
                status = "Negative / احتمال فقدان التلامس"
            elif abs(reaction) <= 0.001:
                status = "Zero Load / حمل صفري"
            else:
                status = "Compression / ضغط"

            reaction_data.append({
                "Support": f"Wheel {i+1}",
                "X (m)": positions[i, 0],
                "Y (m)": positions[i, 1],
                "Reaction (N)": round(float(reaction), 2),
                "Load (%)": round(float(percentage), 2),
                "Status": status
            })

        st.dataframe(
            reaction_data,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Total Calculated Reactions",
            f"{np.sum(reactions):,.2f} N"
        )
        st.write(
            f"X moment residual: {check[1]:.6f} N.m"
        )

        st.write(
            f"Y moment residual: {check[2]:.6f} N.m"
        )

       # ENGINEERING INTERPRETATION
        st.header("5. Engineering Interpretation")
        st.subheader("Static Equilibrium Analysis")

        st.markdown("**English:**")
        st.write(
            "The aircraft is in static equilibrium when the "
            "sum of all vertical forces and the moments about "
            "the reference axes are balanced."
        )

        st.markdown("**العربية:**")
        st.write(
            "تكون الطائرة في حالة اتزان استاتيكي عندما يكون "
            "مجموع القوى الرأسية ومجموع العزوم حول محاور "
            "المرجع متزنًا."
        )

        st.latex(r"\sum R_i = W")
        st.latex(r"\sum x_i R_i = W x_G")
        st.latex(r"\sum y_i R_i = W y_G")

        st.divider()

        st.subheader("Load Distribution | توزيع الأحمال")

        for i, reaction in enumerate(reactions):
            percentage = (reaction / weight) * 100

            st.write(
                f"Wheel {i+1}: carries "
                f"{percentage:.2f}% of total weight."
            )

            st.caption(
                f"العجلة {i+1}: تتحمل "
                f"{percentage:.2f}% من الوزن الكلي."
            )

            if reaction < -0.001:
                st.warning(
                    f"Wheel {i+1} has a negative reaction. "
                    "The assumed upward-only contact model "
                    "may not be physically feasible."
                )
                st.warning(
                    f"العجلة {i+1} لها رد فعل سالب؛ "
                    "وهذا قد يعني أن نموذج التلامس المفترض "
                    "غير قابل للتحقق فيزيائيًا."
                )

            elif abs(reaction) <= 0.001:
                st.info(
                    f"Wheel {i+1} carries approximately zero load."
                )
                st.info(
                    f"العجلة {i+1} لا تحمل حملًا يُذكر."
                )

            else:
                st.write(
                    "Engineering meaning: This support "
                    "contributes to balancing the aircraft "
                    "according to its position."
                )
                st.caption(
                    "المعنى الهندسي: تساهم نقطة الارتكاز "
                    "في اتزان الطائرة حسب موقعها الهندسي."
                )

        st.divider()

        st.subheader("Moment Equilibrium | اتزان العزوم")

        st.write(
            "The support reactions must balance the moments "
            "produced by the aircraft weight about the "
            "reference axes."
        )
        st.caption(
            "يجب أن توازن ردود أفعال نقاط الارتكاز "
            "العزوم الناتجة عن وزن الطائرة حول محاور المرجع."
        )

        st.write(f"X moment residual: {check[1]:.6f} N.m")
        st.write(f"Y moment residual: {check[2]:.6f} N.m")

        if np.allclose(check, 0, atol=1e-6):
            st.success("Equilibrium conditions are satisfied.")
            st.success("تحققت شروط الاتزان الاستاتيكي.")
        else:
            st.warning("There is a numerical equilibrium error.")
            st.warning("يوجد فرق عددي في تحقق شروط الاتزان.")

        st.divider()

        st.subheader("Static Determinacy | التحديد الاستاتيكي")

        st.write(
            f"Unknown reactions: {wheel_count}"
        )
        st.write(
            f"Independent equilibrium equations: {matrix_rank}"
        )

        st.latex(
            r"\text{Degree of indeterminacy}="
            r"\text{Unknowns}-\text{Rank}"
        )

        if wheel_count == matrix_rank:
            st.success(
                "The system is statically determinate "
                "for this support geometry."
            )
            st.success(
                "النظام محدد استاتيكيًا وفق هندسة "
                "نقاط الارتكاز المستخدمة."
            )

        else:
            st.warning(
                "The system has more unknown reactions "
                "than independent equilibrium equations."
            )
            st.caption(
                "النظام يحتوي على مجاهيل أكثر من "
                "معادلات الاتزان المستقلة."
            )

        st.info(
            "Engineering note: A four-support system in "
            "this vertical-reaction model generally requires "
            "additional compatibility and stiffness information."
        )
        st.caption(
            "ملاحظة هندسية: نظام الأربع نقاط يحتاج عادةً "
            "إلى معلومات إضافية عن التشوه والتوافق والصلابة "
            "لتحديد ردود الأفعال."
        )
# ==========================================
# 4. CARTESIAN POSITION DIAGRAM
        st.header("4. Cartesian Position Diagram")
        st.caption("مخطط المواقع الهندسية لنقاط الارتكاز ومركز الثقل")

        fig1, ax1 = plt.subplots(figsize=(10, 7))

        ax1.scatter(
            positions[:, 0], positions[:, 1],
            color="blue", s=140, label="Landing Gear"
        )

        ax1.scatter(
            xg, yg, color="red", marker="*", s=300,
            label="Center of Gravity"
        )

        for i, (x, y) in enumerate(positions):
            ax1.annotate(
                f"R{i+1} ({x:.2f}, {y:.2f})",
                (x, y), xytext=(8, 12),
                textcoords="offset points"
            )

        ax1.annotate(
            f"CG ({xg:.2f}, {yg:.2f})",
            (xg, yg), xytext=(10, -20),
            textcoords="offset points", color="red"
        )

        ax1.set_xlabel("X Position (m)")
        ax1.set_ylabel("Y Position (m)")
        ax1.set_title("Landing Gear Cartesian Coordinates")
        ax1.axhline(0, color="black", linewidth=0.8)
        ax1.axvline(0, color="black", linewidth=0.8)
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend()
        ax1.set_aspect("equal", adjustable="datalim")

        st.pyplot(fig1)
        plt.close(fig1)

        st.divider()

        # 5. PROFESSIONAL FREE BODY DIAGRAM
        st.header("5. Professional Free Body Diagram")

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
            closed[:, 0], closed[:, 1],
            linestyle="--", color="gray",
            linewidth=2, label="Landing Gear Structure"
        )

        ax2.scatter(
            positions[:, 0], positions[:, 1],
            marker="^", s=220, color="black",
            label="Landing Gear Supports", zorder=5
        )

        for i in range(wheel_count):
            x, y = positions[i]
            ax2.text(
                x, y - 0.06 * span,
                f"Wheel {i+1}",
                ha="center", fontsize=9
            )

            if matrix_rank == 3 and wheel_count == 3:
                R = reactions[i]
                arrow_length = 0.30 * span * abs(R) / max(abs(weight), 1)
                direction = 1 if R >= 0 else -1

                ax2.annotate(
                    "",
                    xy=(x, y + direction * arrow_length),
                    xytext=(x, y),
                    arrowprops=dict(
                        arrowstyle="-|>", color="blue", lw=2.5
                    )
                )

                ax2.text(
                    x + 0.04 * span,
                    y + direction * (arrow_length + 0.04 * span),
                    f"R{i+1} = {R:.1f} N",
                    color="blue", fontsize=10,
                    fontweight="bold"
                )
            else:
                ax2.annotate(
                    "",
                    xy=(x, y + 0.20 * span),
                    xytext=(x, y),
                    arrowprops=dict(
                        arrowstyle="-|>", color="blue", lw=2.5
                    )
                )
                ax2.text(
                    x + 0.04 * span, y + 0.22 * span,
                    f"R{i+1} (unknown)",
                    color="blue", fontsize=9
                )

        ax2.scatter(
            xg, yg, color="red", marker="*",
            s=300, label="Center of Gravity (CG)", zorder=6
        )

        ax2.annotate(
            "",
            xy=(xg, yg - 0.32 * span),
            xytext=(xg, yg),
            arrowprops=dict(
                arrowstyle="-|>", color="red", lw=3
            )
        )

        ax2.text(
            xg + 0.04 * span, yg - 0.36 * span,
            f"W = {weight:.1f} N",
            color="red", fontsize=11, fontweight="bold"
        )

        ax2.set_title(
            "Aircraft Landing Gear - Free Body Diagram",
            fontsize=14, fontweight="bold", pad=18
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
            "For indeterminate systems, reaction magnitudes are unknown."
        )
