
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

st.markdown("""
This application analyzes aircraft landing gear reactions,
evaluates static determinacy, and visualizes the support geometry.

يحلل هذا التطبيق ردود أفعال معدات هبوط الطائرة،
ويحدد طبيعة النظام الاستاتيكية، ويعرض المواقع والقوى هندسيًا.
""")

st.divider()

# ==========================================
# 1. INPUT PARAMETERS
# ==========================================

st.header("1. Input Parameters | بيانات الطائرة")

col1, col2 = st.columns(2)

with col1:
    weight = st.number_input(
        "Total Aircraft Weight (N) | وزن الطائرة",
        min_value=0.001,
        value=1000.0,
        step=100.0
    )

with col2:
    wheel_count = st.selectbox(
        "Number of Support Points | عدد نقاط الارتكاز",
        [3, 4]
    )

st.subheader("Center of Gravity | مركز الثقل")

cg1, cg2 = st.columns(2)

with cg1:
    xg = st.number_input(
        "CG X Coordinate (m)",
        value=2.0,
        step=0.5
    )

with cg2:
    yg = st.number_input(
        "CG Y Coordinate (m)",
        value=0.0,
        step=0.5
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
            key=f"x_{i}"
        )

    with col2:
        py = st.number_input(
            f"Y Position - Wheel {i+1} (m)",
            value=default_points[i][1],
            key=f"y_{i}"
        )

    points.append([px, py])

positions = np.array(points, dtype=float)

st.divider()

# ==========================================
# 3. EQUILIBRIUM ANALYSIS
# ==========================================

st.header("3. Analysis Results | نتائج التحليل")

# Equilibrium equations:
# Sum R = W
# Sum xR = W*xg
# Sum yR = W*yg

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

# Check duplicate support coordinates
unique_positions = np.unique(positions, axis=0)
duplicate_points = len(unique_positions) != wheel_count

# Check geometry
st.subheader("Equilibrium Matrix")

st.code(
    "A =\n" + np.array2string(A, precision=3)
)

st.subheader("Right-Hand Side Vector")

st.code(
    "b =\n" + np.array2string(b, precision=3)
)

st.latex(r"\sum R_i = W")

st.latex(r"\sum x_i R_i = Wx_G")

st.latex(r"\sum y_i R_i = Wy_G")

# Metrics
m1, m2, m3 = st.columns(3)

m1.metric("Unknown Reactions", unknowns)
m2.metric("Independent Equations", independent_equations)
m3.metric("Matrix Rank", matrix_rank)

st.divider()

# ==========================================
# 4. SOLUTION CLASSIFICATION
# ==========================================

st.header("4. Static Determinacy")

reactions = None
solution_exists = False

if duplicate_points:

    st.error(
        "Duplicate support coordinates detected. "
        "Each support must have a distinct position."
    )

    st.error(
        "تم اكتشاف نقاط ارتكاز لها الإحداثيات نفسها. "
        "يجب أن يكون لكل نقطة موقع مختلف."
    )

elif matrix_rank < 3:

    st.error(
        "INSUFFICIENT INDEPENDENT EQUILIBRIUM EQUATIONS"
    )

    st.warning(
        "The support geometry does not provide three "
        "independent equilibrium equations. "
        "A unique reaction solution cannot be determined."
    )

    st.warning(
        "هندسة نقاط الارتكاز لا توفر ثلاث معادلات اتزان مستقلة، "
        "لذلك لا يمكن إيجاد حل وحيد لردود الأفعال."
    )

elif wheel_count > matrix_rank:

    st.warning("STATICALLY INDETERMINATE SYSTEM")

    st.write(
        "There are more unknown reactions than independent "
        "equilibrium equations."
    )

    st.write(
        "النظام غير محدد استاتيكيًا؛ لأن عدد المجاهيل أكبر "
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
        "stiffness information are required to calculate "
        "individual reactions."
    )

    st.caption(
        "نحتاج إلى معادلات توافق التشوه ومعلومات الصلابة "
        "لحساب ردود الأفعال الفردية."
    )

else:

    # Unique solution for three non-collinear supports
    reactions = np.linalg.solve(A, b)
    solution_exists = True

    st.success("STATICALLY DETERMINATE SYSTEM")

    st.write(
        "The system has a unique solution using the "
        "three independent equilibrium equations."
    )

    st.write(
        "النظام محدد استاتيكيًا وله حل وحيد باستخدام "
        "معادلات الاتزان الثلاث المستقلة."
    )

    st.latex(
        r"Degree\ of\ Indeterminacy = 3 - 3 = 0"
    )

st.divider()

# ==========================================
# 5. REACTION FORCES AND LOAD DISTRIBUTION
# ==========================================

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

    st.subheader("Individual Reaction Forces")

    cols = st.columns(wheel_count)

    for i, reaction in enumerate(reactions):

        cols[i].metric(
            f"Wheel {i+1}",
            f"{reaction:.2f} N",
            f"{reaction / weight * 100:.2f}%"
        )

    # ======================================
    # EQUILIBRIUM VERIFICATION
    # ======================================

    st.header("6. Equilibrium Verification")

    check = A @ reactions - b

    calculated_force = np.sum(reactions)

    calculated_x_moment = np.sum(
        positions[:, 0] * reactions
    )

    calculated_y_moment = np.sum(
        positions[:, 1] * reactions
    )

    verification1, verification2 = st.columns(2)

    with verification1:

        st.write("**Vertical Force Equilibrium**")

        st.latex(r"\sum R_i = W")

        st.write(
            f"Calculated = {calculated_force:.4f} N"
        )

        st.write(
            f"Applied Weight = {weight:.4f} N"
        )

        st.write(
            f"Difference = {check[0]:.8f} N"
        )

    with verification2:

        st.write("**Moment Equilibrium**")

        st.latex(r"\sum x_i R_i = Wx_G")

        st.write(
            f"X Moment = {calculated_x_moment:.4f} N.m"
        )

        st.latex(r"\sum y_i R_i = Wy_G")

        st.write(
            f"Y Moment = {calculated_y_moment:.4f} N.m"
        )

    if np.allclose(check, 0, atol=1e-6):

        st.success(
            "All equilibrium equations are satisfied."
        )

        st.success(
            "تحققت جميع معادلات الاتزان."
        )

    else:

        st.warning(
            "A numerical difference was detected."
        )

    # ======================================
    # NEGATIVE REACTION INTERPRETATION
    # ======================================

    st.subheader("Engineering Interpretation")

    for i, reaction in enumerate(reactions):

        percentage = reaction / weight * 100

        if reaction < -0.001:

            st.warning(
                f"Wheel {i+1}: Negative reaction "
                f"({reaction:.2f} N). "
                "This may indicate loss of contact "
                "in an upward-only support model."
            )

            st.caption(
                f"العجلة {i+1}: رد فعل سالب؛ "
                "قد يشير ذلك إلى فقدان التلامس."
            )

        elif abs(reaction) <= 0.001:

            st.info(
                f"Wheel {i+1}: Approximately zero load."
            )

            st.caption(
                f"العجلة {i+1}: لا تحمل حملًا يُذكر."
            )

        else:

            st.write(
                f"Wheel {i+1} carries "
                f"{percentage:.2f}% of the aircraft weight."
            )

            st.caption(
                f"العجلة {i+1} تتحمل "
                f"{percentage:.2f}% من وزن الطائرة."
            )

    st.divider()

    # ======================================
    # CSV REPORT DOWNLOAD
    # ======================================

    st.header("7. Download Analysis Report")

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
        "Individual reaction values and the CSV reaction "
        "report are available only when a unique solution exists."
    )

st.divider()

# ==========================================
# 8. CARTESIAN POSITION DIAGRAM
# ==========================================

st.header("8. Cartesian Position Diagram")

st.caption(
    "Landing gear support positions and aircraft center of gravity."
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

# ==========================================
# 9. PROFESSIONAL FREE BODY DIAGRAM
# ==========================================

st.header("9. Professional Free Body Diagram")

st.caption(
    "Schematic representation of aircraft weight "
    "and landing gear reactions."
)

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

# Landing gear structure
ax2.plot(
    closed[:, 0],
    closed[:, 1],
    linestyle="--",
    color="gray",
    linewidth=2,
    label="Landing Gear Structure"
)

# Support points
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

# Aircraft weight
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
    "Note: Force arrows are schematic and are not drawn to scale. "
    "Unknown reactions are shown schematically when no unique "
    "solution is available."
)

st.divider()

# ==========================================
# 10. ENGINEERING THEORY
# ==========================================

st.header("10. Engineering Theory | النظرية الهندسية")

st.subheader("Static Equilibrium Conditions")

st.markdown("""
For an aircraft under vertical loading, equilibrium requires:

بالنسبة للطائرة تحت تأثير الأحمال الرأسية، يجب تحقق شروط الاتزان:
""")

st.latex(r"\sum F_z = 0")

st.latex(r"\sum M_x = 0")

st.latex(r"\sum M_y = 0")

st.markdown("""
The reaction forces balance the aircraft weight and its moments
about the reference axes.

توازن ردود الأفعال وزن الطائرة والعزوم الناتجة عنه حول محاور المرجع.
""")

st.subheader("Static Determinacy")

st.markdown("""
A system is statically determinate when the number of independent
unknown reactions equals the number of independent equilibrium
equations and the equilibrium matrix has full rank.

يكون النظام محددًا استاتيكيًا عندما يتساوى عدد المجاهيل المستقلة
مع عدد معادلات الاتزان المستقلة وتكون رتبة المصفوفة كاملة.
""")

st.latex(
    r"Degree\ of\ Indeterminacy = "
    r"Number\ of\ Unknowns - Matrix\ Rank"
)

st.info(
    "This application uses a vertical-reaction model. "
    "It does not calculate structural deformation or support stiffness."
)

st.caption(
    "يعتمد التطبيق نموذج ردود الأفعال الرأسية فقط، "
    "ولا يحسب التشوهات الإنشائية أو صلابة نقاط الارتكاز."
)

st.divider()

st.caption(
    "Aircraft Landing Gear Reaction Solver | "
    "Engineering Static Equilibrium Project"
)
