import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ============================================================
# AIRCRAFT LANDING GEAR SOLVER | ENGINEERING STATICS
# ============================================================

st.set_page_config(
    page_title="Aircraft Landing Gear Solver",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------- THEME ---------------------------

NAVY = "#142B40"
BLUE = "#2878A5"
STEEL = "#52758B"
LIGHT = "#F1F5F8"
WHITE = "#FFFFFF"
DARK = "#1E293B"
GREEN = "#16845B"
RED = "#C43D3D"
GOLD = "#D69B32"

st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: #F1F5F8 !important;
        color: #1E293B !important;
    }
    .block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1450px;}
    h1, h2, h3, h4, p, li, label {color: #1E293B;}
    [data-testid="stMarkdownContainer"] {color: #1E293B;}
    [data-testid="stWidgetLabel"] p {color: #142B40 !important; font-weight: 650 !important;}

    [data-testid="stSidebar"] {background: #142B40 !important;}
    [data-testid="stSidebar"] * {color: #FFFFFF !important;}

    /* Inputs: readable dark text on white background */
    div[data-baseweb="input"] {
        background: #FFFFFF !important;
        border: 1px solid #B8C7D2 !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="input"] input {
        background: #FFFFFF !important;
        color: #142B40 !important;
        -webkit-text-fill-color: #142B40 !important;
        caret-color: #142B40 !important;
    }
    div[data-baseweb="select"] > div {
        background: #FFFFFF !important;
        border: 1px solid #B8C7D2 !important;
    }
    div[data-baseweb="select"] * {color: #142B40 !important;}
    [data-testid="stNumberInput"] button {
        color: #142B40 !important;
        background: #E8EEF3 !important;
    }

    /* All buttons: explicit high-contrast text and background */
    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button {
        background: #142B40 !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        border: 1px solid #142B40 !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
        min-height: 43px;
    }
    .stButton > button *,
    .stDownloadButton > button *,
    [data-testid="stFormSubmitButton"] > button * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        background: #2878A5 !important;
        border-color: #2878A5 !important;
        color: #FFFFFF !important;
    }
    .stButton > button:disabled,
    .stDownloadButton > button:disabled {
        background: #718394 !important;
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    button[data-baseweb="tab"] {color: #142B40 !important; font-weight: 700 !important;}
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #2878A5 !important;
        border-bottom-color: #2878A5 !important;
    }
    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #D8E1E8 !important;
        border-radius: 12px !important;
        padding: 13px !important;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {color: #142B40 !important;}
    [data-testid="stDataFrame"] {background: #FFFFFF !important;}
    [data-testid="stAlert"] {border-radius: 10px;}
    .hero {
        background: linear-gradient(115deg, #142B40, #245B7A);
        padding: 28px; border-radius: 16px; margin-bottom: 20px;
    }
    .hero h1 {color: #FFFFFF !important; margin: 0 0 8px 0;}
    .hero p {color: #E6F0F6 !important; margin: 0;}
    .info-card {
        background: #FFFFFF; border: 1px solid #D8E1E8;
        border-left: 5px solid #2878A5; padding: 15px;
        border-radius: 9px; margin: 9px 0; color: #1E293B;
    }
    .footer {
        text-align: center; color: #64748B; padding: 18px;
        border-top: 1px solid #D8E1E8; margin-top: 28px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------- HELPERS ---------------------------

def equilibrium_matrix(weight, xg, yg, supports):
    """Vertical reactions at (x,y): sum R=W, sum xR=WxG, sum yR=WyG."""
    A = np.array(
        [
            [1.0] * len(supports),
            [p[0] for p in supports],
            [p[1] for p in supports],
        ],
        dtype=float,
    )
    rhs = np.array([weight, weight * xg, weight * yg], dtype=float)
    rank_a = int(np.linalg.matrix_rank(A))
    rank_aug = int(np.linalg.matrix_rank(np.column_stack((A, rhs))))
    return A, rhs, rank_a, rank_aug


def plot_plan_view(supports, xg, yg, weight, reactions=None):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    xs = [p[0] for p in supports]
    ys = [p[1] for p in supports]

    ax.scatter(xs, ys, s=170, marker="s", color=BLUE,
               edgecolors=NAVY, linewidths=1.5, label="Supports", zorder=3)

    for i, (x, y) in enumerate(supports):
        ax.annotate(f"Support {i+1}", (x, y), xytext=(7, 9),
                    textcoords="offset points", fontsize=9, color=NAVY)
        if reactions is not None:
            ax.annotate(f"R{i+1}={reactions[i]:.1f} N", (x, y),
                        xytext=(7, -17), textcoords="offset points",
                        fontsize=8, color=GREEN)

    ax.scatter([xg], [yg], color=RED, marker="*", s=280,
               label="Center of gravity", zorder=4)
    ax.annotate("CG", (xg, yg), xytext=(9, 9),
                textcoords="offset points", color=RED, weight="bold")
    ax.set_title("Landing Gear Layout — Top View", color=NAVY, weight="bold")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.axis("equal")
    ax.legend()
    ax.text(0.02, 0.02, f"Aircraft weight: {weight:.2f} N",
            transform=ax.transAxes, fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "#D8E1E8"})
    fig.tight_layout()
    return fig


def plot_side_fbd(weight, a, b, xg):
    """Side-view (2D) FBD of the isolated aircraft with a fourth tail wheel."""
    fig, ax = plt.subplots(figsize=(12, 5.8))
    body, wheel_y, r = 2.0, 1.15, 0.17
    L = b  # drawing scale along the fuselage

    # Isolated aircraft (the ground is removed and replaced by forces)
    ax.plot([-0.12 * L, 1.06 * L], [body, body], color=NAVY,
            linewidth=16, solid_capstyle="round")
    ax.plot([0.97 * L, 1.08 * L], [body, body + 0.8], color=NAVY, linewidth=5)
    ax.plot([a - 0.12 * L, a + 0.04 * L], [body, body - 0.25],
            color=STEEL, linewidth=6)

    wheels = [(0.0, "$N_N$", "Nose wheel"),
              (a, "$N_M = N_{M1}+N_{M2}$", "Main wheels (2)"),
              (b, "$N_T$", "Added tail wheel")]
    for x, force, name in wheels:
        ax.plot([x, x], [wheel_y, body], color=STEEL, linewidth=2.5)
        ax.plot([x], [wheel_y], marker="o", markersize=22, color="white",
                markeredgecolor=BLUE, markeredgewidth=2.5, zorder=3)
        ax.annotate("", xy=(x, wheel_y - r), xytext=(x, -0.05),
                    arrowprops={"arrowstyle": "-|>", "color": GREEN, "lw": 2.6})
        ax.text(x, -0.3, force, ha="center", color=GREEN, fontsize=12,
                weight="bold")
        ax.text(x, -0.58, name, ha="center", fontsize=9, color=DARK)

    # Weight acting at the center of gravity G
    ax.plot([xg], [body], marker="o", markersize=9, color=GOLD, zorder=5)
    ax.annotate("", xy=(xg, body), xytext=(xg, 3.35),
                arrowprops={"arrowstyle": "-|>", "color": RED, "lw": 2.8},
                zorder=6)
    ax.text(xg, 3.45, f"W = {weight:,.0f} N", ha="center", color=RED,
            fontsize=12, weight="bold")
    ax.text(xg + 0.015 * L, body + 0.22, "G", color=RED, fontsize=11,
            weight="bold")

    # Horizontal dimensions measured from the nose wheel
    for y, end_x, label in [(-0.95, xg, "$x_G$"), (-1.35, a, "a"),
                            (-1.75, b, "b")]:
        if end_x > 0:
            ax.annotate("", xy=(end_x, y), xytext=(0, y),
                        arrowprops={"arrowstyle": "<->", "color": NAVY,
                                    "shrinkA": 0, "shrinkB": 0})
        ax.text(end_x / 2, y + 0.07, f"{label} = {end_x:g} m", ha="center",
                color=NAVY, fontsize=10)
        ax.plot([end_x, end_x], [y - 0.08, y + 0.08], color=NAVY, lw=1)
    ax.plot([0, 0], [-1.85, -0.75], color=NAVY, lw=1)

    ax.set_title("Free-Body Diagram — Side View (2D), with a Fourth Tail Wheel",
                 color=NAVY, weight="bold", fontsize=14)
    ax.set_xlim(-0.2 * L, 1.18 * L)
    ax.set_ylim(-2.0, 3.8)
    ax.axis("off")
    fig.tight_layout()
    return fig


def figure_png(fig):
    """Convert a Matplotlib figure to PNG bytes for download."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=220, bbox_inches="tight",
                facecolor="white")
    buffer.seek(0)
    data = buffer.getvalue()
    plt.close(fig)
    return data


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


# --------------------------- HEADER ---------------------------

st.markdown(
    """
    <div class="hero">
      <h1>✈️ Aircraft Landing Gear Solver</h1>
      <p>ENGINEERING STATICS PROJECT<br>
      Equilibrium Analysis | Reaction Forces | Free-Body Diagrams |
      Static Determinacy</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## ✈️ PROJECT MENU")
    st.markdown("---")
    st.markdown("### Aircraft Statics")
    st.write("Interactive analysis of landing gear reactions and static determinacy.")
    st.markdown("---")
    st.markdown("### Features")
    st.write(
        "✓ Reaction force calculator\n\n"
        "✓ Matrix rank analysis\n\n"
        "✓ Static determinacy\n\n"
        "✓ Free-body diagrams\n\n"
        "✓ Equilibrium verification\n\n"
        "✓ CSV and PNG downloads\n\n"
        "✓ Textbook problem C5–3"
    )
    st.markdown("---")
    st.caption("Mechanical Engineering | Statics")

tab2, tab1, tab4 = st.tabs([
    "📘 Textbook Problem C5–3",
    "⚙️ Landing Gear Solver",
    "📚 Theory & Equations",
])

# ============================================================
# TAB 1 — MAIN CALCULATOR
# ============================================================

with tab1:
    st.header("Landing Gear Reaction Calculator")
    st.write(
        "Calculate vertical support reactions using the equilibrium "
        "equations for a rigid aircraft."
    )
    st.markdown(
        '<div class="info-card"><b>Model assumption:</b> '
        'All support reactions are vertical. The aircraft is treated '
        'as a rigid body in static equilibrium.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        weight = st.number_input("Aircraft Weight W (N)", min_value=0.01,
                                 value=1000.0, step=100.0, key="main_w")
        xg = st.number_input("Center of Gravity X (m)", value=2.0,
                             step=0.5, key="main_xg")
    with c2:
        count = st.selectbox("Number of Supports", [3, 4], index=0,
                             key="main_count")
        yg = st.number_input("Center of Gravity Y (m)", value=0.0,
                             step=0.5, key="main_yg")

    st.subheader("Support Coordinates")
    defaults = [(0.0, 0.0), (4.0, -2.0), (4.0, 2.0), (8.0, 0.0)]
    supports = []
    cols = st.columns(count)
    for i in range(count):
        with cols[i]:
            st.markdown(f"**Support {i+1}**")
            sx = st.number_input(f"X{i+1} (m)", value=defaults[i][0],
                                 step=0.5, key=f"main_sx_{i}")
            sy = st.number_input(f"Y{i+1} (m)", value=defaults[i][1],
                                 step=0.5, key=f"main_sy_{i}")
            supports.append((sx, sy))

    if st.button("🚀 SOLVE EQUILIBRIUM", type="primary",
                 width="stretch", key="solve_main"):
        A, rhs, rank_a, rank_aug = equilibrium_matrix(weight, xg, yg, supports)
        st.session_state["main_result"] = {
            "A": A, "rhs": rhs, "rank": rank_a, "rank_aug": rank_aug,
            "supports": supports, "weight": weight, "xg": xg, "yg": yg,
            "count": count,
        }
        if rank_a != rank_aug:
            st.session_state["main_result"]["status"] = "inconsistent"
        elif rank_a < 3:
            st.session_state["main_result"]["status"] = "unstable"
        elif rank_a == count:
            st.session_state["main_result"]["status"] = "unique"
            st.session_state["main_result"]["reactions"] = np.linalg.lstsq(
                A, rhs, rcond=None
            )[0]
        else:
            st.session_state["main_result"]["status"] = "indeterminate"

    result = st.session_state.get("main_result")
    if result:
        st.divider()
        st.subheader("Analysis Results")
        m1, m2, m3 = st.columns(3)
        m1.metric("Unknown Reactions", result["count"])
        m2.metric("Matrix Rank", result["rank"])
        m3.metric("Independent Equations", result["rank"])

        if result["status"] == "unique":
            reactions = result["reactions"]
            st.success("The system has a unique equilibrium solution.")
            df = pd.DataFrame({
                "Support": [f"R{i+1}" for i in range(len(reactions))],
                "X (m)": [p[0] for p in result["supports"]],
                "Y (m)": [p[1] for p in result["supports"]],
                "Reaction (N)": reactions,
            })
            st.dataframe(df, width="stretch", hide_index=True)

            if np.any(reactions < -1e-7):
                st.warning(
                    "At least one calculated reaction is negative. "
                    "A wheel cannot normally pull the aircraft downward; "
                    "this may indicate that a support loses contact."
                )

            calculated = result["A"] @ reactions
            residual = calculated - result["rhs"]
            st.subheader("Equilibrium Verification")
            v1, v2, v3 = st.columns(3)
            v1.metric("ΣR", f"{calculated[0]:.3f} N")
            v2.metric("ΣxR", f"{calculated[1]:.3f} N·m")
            v3.metric("ΣyR", f"{calculated[2]:.3f} N·m")
            st.code(
                f"Force residual: {residual[0]:.8g}\n"
                f"X-moment residual: {residual[1]:.8g}\n"
                f"Y-moment residual: {residual[2]:.8g}"
            )
            if np.allclose(calculated, result["rhs"]):
                st.success("Equilibrium verification successful.")
            else:
                st.error("The equilibrium equations are not satisfied.")

            st.download_button(
                "⬇️ Download Reaction Results (CSV)",
                data=csv_bytes(df),
                file_name="aircraft_reactions.csv",
                mime="text/csv",
                width="stretch",
            )

        elif result["status"] == "unstable":
            st.error(
                "Improperly supported: the supports are collinear or coincide, "
                "so they cannot resist moments about every horizontal axis."
            )

        elif result["status"] == "indeterminate":
            degree = result["count"] - result["rank"]
            st.warning("The system is statically indeterminate.")
            st.latex(r"D_s = n - \operatorname{rank}(A)")
            st.latex(f"D_s = {result['count']} - {result['rank']} = {degree}")
            st.info(
                "Equilibrium alone cannot determine every reaction. "
                "Additional deformation compatibility and stiffness "
                "information is required."
            )
        else:
            st.error(
                "The system is inconsistent: the entered loading and "
                "support geometry cannot satisfy all equilibrium equations."
            )

        fig = plot_plan_view(result["supports"], result["xg"], result["yg"],
                             result["weight"], result.get("reactions"))
        st.subheader("Support Layout — Top View")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Enter the aircraft data and press SOLVE EQUILIBRIUM.")

# ============================================================
# TAB 2 — TEXTBOOK QUESTION C5–3
# ============================================================

with tab2:
    st.header("Textbook Problem C5–3")
    st.markdown(
        "**Question:** Like all aircraft, this jet plane rests on three "
        "wheels. Why not use an additional wheel at the tail for better "
        "support? (Can you think of any other reason for not including "
        "this wheel?) If there was a fourth tail wheel, draw a free-body "
        "diagram of the plane from a side (2D) view, and show why one "
        "would not be able to determine all the wheel reactions using "
        "the equations of equilibrium."
    )
    st.caption("Prob. C5–3 — R. C. Hibbeler, Engineering Mechanics: Statics")

    st.divider()
    st.subheader("1. Why not add a tail wheel for better support?")
    st.write(
        "Three non-collinear wheels are already enough for stable support, "
        "as long as the center of gravity lies inside the triangle they form."
    )
    support_reasons = [
        ("All wheels stay in contact",
         "Three points always define a plane, so all three wheels can touch "
         "an uneven runway. With four, one wheel may lift or carry much more "
         "load than intended."),
        ("Predictable loads",
         "With three wheels the reactions follow from equilibrium alone. With "
         "a fourth, they depend on strut stiffness, tire pressure, airframe "
         "flexibility, and runway shape."),
    ]
    other_reasons = [
        ("Rotation at takeoff and landing flare",
         "The aircraft must pitch nose-up about its main wheels. A wheel under "
         "the tail would limit this rotation and could strike the runway."),
        ("Weight, drag, and space",
         "Another wheel, strut, and retraction bay add mass and fuel burn, take "
         "up room in the slender tail, and add drag if exposed."),
        ("Cost and reliability",
         "Extra parts must be built, inspected, and maintained, and can fail."),
    ]
    for group, items in [("Support", support_reasons),
                         ("Other reasons", other_reasons)]:
        st.markdown(f"**{group}**")
        for heading, explanation in items:
            st.markdown(
                f'<div class="info-card"><b>{heading}</b><br>{explanation}</div>',
                unsafe_allow_html=True,
            )

    st.divider()
    st.subheader("2. Free-body diagram (side view)")
    left, right = st.columns(2)
    with left:
        W = st.number_input("Aircraft weight W (N)", min_value=0.01,
                            value=10000.0, step=500.0, key="c5_W")
        a = st.number_input("Nose-to-main gear distance a (m)",
                            min_value=0.01, value=4.0, step=0.5, key="c5_a")
    with right:
        b = st.number_input("Nose-to-tail wheel distance b (m)",
                            min_value=0.02, value=8.0, step=0.5, key="c5_b")
        xg = st.number_input("Nose-to-CG distance xG (m)", min_value=0.0,
                             value=3.0, step=0.5, key="c5_xg")
    st.caption("Illustrative values: the textbook question gives no numbers.")

    valid_geometry = b > a and xg <= b
    if not valid_geometry:
        st.error("Check geometry: require b > a and xG ≤ b.")
    else:
        fig = plot_side_fbd(W, a, b, xg)
        st.pyplot(fig)
        st.download_button(
            "⬇️ Download FBD as PNG", data=figure_png(fig),
            file_name="C5-3_free_body_diagram.png", mime="image/png",
            width="stretch",
        )
        st.info(
            "The two main wheels coincide in the side view, so they appear as "
            "one force N_M (their sum)."
        )

    st.divider()
    st.subheader("3. Equations of equilibrium")
    st.write("No horizontal forces act, so this equation is satisfied identically:")
    st.latex(r"\sum F_x = 0 \quad (0=0)")
    st.write("Vertical forces:")
    st.latex(r"+\uparrow\sum F_y=0:\qquad N_N+N_M+N_T-W=0")
    st.write("Moments about the nose wheel (counterclockwise positive):")
    st.latex(r"\circlearrowleft+\sum M_N=0:\qquad a\,N_M+b\,N_T-x_G W=0")
    k1, k2, k3 = st.columns(3)
    k1.metric("Unknown reactions", "3")
    k2.metric("Useful equations", "2")
    k3.metric("Degree of indeterminacy", "1")
    st.warning("STATICALLY INDETERMINATE: 3 unknowns > 2 independent equations")
    st.write(
        "Taking moments about another point adds nothing new: it is only a "
        "combination of the two equations above."
    )

    st.divider()
    st.subheader("4. Proof: infinitely many solutions")
    if valid_geometry and xg > 0:
        st.write("Choose any tail reaction, then solve for the other two:")
        st.latex(r"N_M=\frac{x_G W-b\,N_T}{a},\qquad N_N=W-N_M-N_T")
        # Range of N_T that keeps every reaction compressive (>= 0)
        t_min = max(0.0, W * (xg - a) / (b - a))
        t_max = W * xg / b
        if t_max - t_min > 1e-9:
            share = st.slider("Assumed N_T (% of its admissible range)",
                              0, 100, 50, key="c5_share")
            NT = t_min + (t_max - t_min) * share / 100
        else:
            NT = t_max
        NM = (xg * W - b * NT) / a
        NN = W - NM - NT
        r1, r2, r3 = st.columns(3)
        r1.metric("N_N", f"{NN:,.1f} N")
        r2.metric("N_M", f"{NM:,.1f} N")
        r3.metric("N_T (assumed)", f"{NT:,.1f} N")
        samples = np.linspace(t_min, t_max, 5)
        nm = (xg * W - b * samples) / a
        table = pd.DataFrame({
            "N_N (N)": W - nm - samples,
            "N_M (N)": nm,
            "N_T (N)": samples,
        }).round(1)
        table = table.mask(table.abs() < 0.05, 0.0)
        table["ΣFy residual"] = 0.0 + np.round(table.iloc[:, :3].sum(axis=1) - W, 0)
        st.dataframe(table, width="stretch", hide_index=True)
        st.success(
            "Every row satisfies equilibrium, so equilibrium alone cannot say "
            "which one actually occurs."
        )
    else:
        st.info("Enter a valid geometry with xG > 0 to see the solutions.")

    st.divider()
    st.subheader("5. Is it different with the two main wheels separate?")
    st.write(
        "In 3D there are four unknowns (N_N, N_M1, N_M2, N_T) and three "
        "equations (ΣFz, ΣMx, ΣMy), so the degree of indeterminacy is still one:"
    )
    st.latex(r"D_s = 4-3 = 1")
    st.write("Check this in the **Landing Gear Solver** tab with 4 supports.")

    st.divider()
    st.subheader("6. Conclusion")
    st.markdown(
        """
        <div class="info-card">
        A tail wheel is not needed for support and would hinder takeoff
        rotation while adding weight, drag, and cost. With it, the side-view
        FBD has three unknown reactions but only two independent equilibrium
        equations, so they cannot all be determined. Deformation
        (compatibility) and landing-gear stiffness relations are also needed.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# TAB 3 — THEORY
# ============================================================

with tab4:
    st.header("Theory & Engineering Equations")

    st.subheader("1. Static equilibrium")
    st.write(
        "A rigid body is in static equilibrium when the resultant "
        "force and resultant moment acting on it are zero."
    )
    st.latex(r"\sum \vec{F}=0")
    st.latex(r"\sum \vec{M}=0")

    st.divider()
    st.subheader("2. Two-dimensional equilibrium")
    st.write("For a planar rigid body, the three equations are:")
    st.latex(r"\sum F_x=0")
    st.latex(r"\sum F_y=0")
    st.latex(r"\sum M=0")

    st.divider()
    st.subheader("3. Vertical reaction model")
    st.write("For vertical reactions at support coordinates (x, y):")
    st.latex(r"\sum R_i=W")
    st.latex(r"\sum x_iR_i=Wx_G")
    st.latex(r"\sum y_iR_i=Wy_G")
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

    st.divider()
    st.subheader("4. Static determinacy")
    st.write(
        "For the implemented matrix model, a unique solution requires "
        "the system to be consistent and the matrix rank to equal the "
        "number of unknown reactions."
    )
    st.latex(r"D_s=n-\operatorname{rank}(A)")
    st.write(
        "If the degree is positive, equilibrium alone is insufficient. "
        "Compatibility and stiffness information may be required."
    )

    st.divider()
    st.subheader("5. Determinate vs. indeterminate")
    comparison = pd.DataFrame({
        "Statically determinate": [
            "Unique reactions can be found",
            "Equilibrium equations are sufficient",
            "No extra compatibility equations are needed for the reactions",
        ],
        "Statically indeterminate": [
            "Reactions cannot all be found from equilibrium alone",
            "Equilibrium equations are insufficient",
            "Compatibility and stiffness information is required",
        ],
    })
    st.dataframe(comparison, width="stretch", hide_index=True)

    st.divider()
    st.subheader("6. Engineering applications")
    st.write(
        "Static determinacy is important in aircraft landing gear, "
        "bridges, structural frames, machine supports, foundations, "
        "and mechanical load-distribution systems."
    )

# --------------------------- FOOTER ---------------------------

st.markdown(
    """
    <div class="footer">
      <b>Aircraft Landing Gear Solver</b><br>
      Engineering Statics Project | Mechanical Engineering
    </div>
    """,
    unsafe_allow_html=True,
)
