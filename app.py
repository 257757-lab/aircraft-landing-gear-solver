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

        st.subheader("Equilibrium Verification")

        st.write(
            f"Vertical force balance: "
            f"{np.sum(reactions):.2f} N"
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
        # FREE BODY DIAGRAM
        st.header("4. Free Body Diagram")

        fig, ax = plt.subplots(figsize=(9, 7))

        ax.scatter(
            positions[:, 0],
            positions[:, 1],
            color="blue",
            s=130,
            label="Landing Gear"
        )

        ax.scatter(
            xg, yg,
            color="red",
            marker="*",
            s=250,
            label="Center of Gravity"
        )

        for i, (x, y) in enumerate(positions):
            ax.annotate(
                f"R{i+1} = {reactions[i]:.1f} N",
                (x, y),
                xytext=(8, 10),
                textcoords="offset points"
            )

            ax.annotate(
                "",
                xy=(x, y + reactions[i] / weight),
                xytext=(x, y),
                arrowprops=dict(
                    arrowstyle="->",
                    color="blue",
                    lw=2
                )
            )

        ax.annotate(
            "Weight W",
            xy=(xg, yg - 0.8),
            xytext=(xg, yg),
            arrowprops=dict(
                arrowstyle="->",
                color="red",
                lw=2
            ),
            color="red"
        )

        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")
        ax.set_title("Landing Gear Reaction Diagram")
        ax.grid(True)
        ax.legend()
        ax.axis("equal")

        st.pyplot(fig)

    st.divider()

    st.caption(
        "Engineering model: Vertical reactions at point supports. "
        "Positive reactions are upward."
    )

st.info(
    "Note: This is a simplified rigid-body equilibrium model. "
    "An indeterminate system requires additional structural "
    "stiffness and deformation information."
)
