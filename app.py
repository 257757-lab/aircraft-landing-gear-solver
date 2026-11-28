import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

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
   /* Fix success message visibility */
[data-testid="stAlert"][kind="success"] {
    background-color: #DCFCE7 !important;
    border: 1px solid #86EFAC !important;
}

[data-testid="stAlert"][kind="success"] p,
[data-testid="stAlert"][kind="success"] div,
[data-testid="stAlert"][kind="success"] span {
    color: #14532D !important;
    -webkit-text-fill-color: #14532D !important;
}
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
    """Side-view FBD: four individual vertical wheel reactions."""
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ground = 0.35
    body = 2.1

    # Ground and simplified fuselage
    ax.plot([-1, b + 1], [ground, ground], color="#333333", linewidth=2.2)
    ax.plot([-0.55, 0, b * 0.45, b, b + 0.5],
            [body, body + 0.08, body, body, body + 0.12],
            color=NAVY, linewidth=6, solid_capstyle="round")
    ax.plot([-0.55, -0.9], [body, body - 0.15], color=NAVY, linewidth=3)
    ax.plot([b + 0.35, b + 0.65], [body + 0.05, body + 0.65],
            color=NAVY, linewidth=3)

    # Wheels. The two main wheels are slightly separated graphically
    # only to make both visible; their theoretical x-coordinate is a.
    wheel_specs = [
        (0.0, "Nose wheel"),
        (a - 0.11, "Main wheel 1"),
        (a + 0.11, "Main wheel 2"),
        (b, "Tail wheel"),
    ]
    for x, _ in wheel_specs:
        ax.add_patch(Circle((x, ground + 0.14), 0.14,
                            fill=False, edgecolor=BLUE, linewidth=2.2))

    # Weight at CG
    ax.annotate("", xy=(xg, body - 0.05), xytext=(xg, body + 1.25),
                arrowprops={"arrowstyle": "->", "color": RED, "lw": 2.8})
    ax.text(xg + 0.13, body + 0.92, "W", color=RED, fontsize=13, weight="bold")
    ax.text(xg + 0.13, body + 0.48, "G (Center of Gravity)",
            color=RED, fontsize=9)

    # Reactions


    # Reactions
    arrow_specs = [
        (0.0, "R_N", -0.02),
        (a - 0.11, "R_M1", -0.12),
        (a + 0.11, "R_M2", 0.12),
        (b, "R_T", 0.02),
    ]
    for x, label, offset in arrow_specs:
        ax.annotate("", xy=(x, body - 0.12), xytext=(x, ground + 0.30),
                    arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 2.2})
        ax.text(x + offset, 1.02, label, ha="center",
                color=GREEN, fontsize=10, weight="bold")

    # Wheel captions
    ax.text(0, 0.03, "Nose wheel", ha="center", fontsize=8.5)
    ax.text(a, 0.03, "Two main wheels\n(overlap in side view)",
            ha="center", fontsize=8.5)
    ax.text(b, 0.03, "Additional tail wheel", ha="center", fontsize=8.5)

    # Dimensions from nose gear
    dimensions = [(-0.48, a, "a"), (-0.91, b, "b"), (-1.34, xg, "x_G")]
    for y, end_x, label in dimensions:
        ax.annotate("", xy=(end_x, y), xytext=(0, y),
                    arrowprops={"arrowstyle": "<->", "color": NAVY})
        ax.text(end_x / 2 if end_x != 0 else 0.1, y - 0.15,
                label, ha="center", color=NAVY, fontsize=10)

    ax.set_title("Aircraft Free-Body Diagram — Side View (2D)",
                 color=NAVY, weight="bold", fontsize=14)
    ax.set_xlabel("Longitudinal position (m)")
    ax.set_yticks([])
    ax.set_xlim(-1.2, b + 1.0)
    ax.set_ylim(-1.75, 3.65)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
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

tab1, tab2, tab3, tab4 = st.tabs([
    "⚙️ Landing Gear Solver",
    "📘 Textbook Problem C5–3",
    "📐 Free-Body Diagram",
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
    defaults = [(0.0, 0.0), (4.0, -2.0), (4.0, 2.0), (-1.0, 0.0)]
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
                 use_container_width=True, key="solve_main"):
        A, rhs, rank_a, rank_aug = equilibrium_matrix(weight, xg, yg, supports)
        st.session_state["main_result"] = {
            "A": A, "rhs": rhs, "rank": rank_a, "rank_aug": rank_aug,
            "supports": supports, "weight": weight, "xg": xg, "yg": yg,
            "count": count,
        }
        if rank_a != rank_aug:
            st.session_state["main_result"]["status"] = "inconsistent"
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
            st.dataframe(df, use_container_width=True, hide_index=True)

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
                use_container_width=True,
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
        "support? Can you think of any other reason for not including "
        "this wheel? If there was a fourth tail wheel, draw a free-body "
        "diagram of the plane from a side (2D) view, and show why one "
        "would not be able to determine all the wheel reactions using "
        "the equations of equilibrium."
    )

    st.divider()
    st.subheader("1. Why does an aircraft normally use three wheels?")
    st.write(
        "A conventional tricycle landing gear has one nose wheel and "
        "two main wheels. This arrangement provides stable ground "
        "support while keeping the landing gear reasonably light "
        "and mechanically simple."
    )
    reasons = [
        ("Additional weight", "An extra wheel, strut, and attachment structure increase aircraft mass."),
        ("Aerodynamic drag", "An exposed additional component can increase air resistance."),
        ("Cost and maintenance", "More components increase manufacturing, inspection, and maintenance costs."),
        ("Mechanical complexity", "An additional landing gear assembly needs structural and mechanical provisions."),
        ("Retraction and storage", "An extra wheel may require additional space and a more complex retraction system."),
        ("Load distribution", "The extra support changes how the aircraft load is shared between the wheels."),
    ]
    for heading, explanation in reasons:
        st.markdown(
            f'<div class="info-card"><b>{heading}</b><br>{explanation}</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("2. Set the aircraft geometry")
    left, right = st.columns(2)
    with left:
        W = st.number_input("Aircraft Weight W (N)", min_value=0.01,
                            value=10000.0, step=500.0, key="c5_W")
        a = st.number_input("Nose-to-main gear distance a (m)",
                            min_value=0.01, value=4.0, step=0.5, key="c5_a")
    with right:
        b = st.number_input("Nose-to-tail wheel distance b (m)",
                            min_value=0.02, value=8.0, step=0.5, key="c5_b")
        xg_c5 = st.number_input("Nose-to-CG distance xG (m)",
                                min_value=0.0, value=3.0, step=0.5, key="c5_xg")

    valid_geometry = b > a and xg_c5 <= b
    if not valid_geometry:
        st.error("Check geometry: b must be greater than a, and xG must not exceed b.")
    else:
        st.success("Geometry is valid.")
        fig = plot_side_fbd(W, a, b, xg_c5)
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "The two main wheels are separated slightly in the illustration "
        "so both can be seen. In the idealized side-view equations, they "
        "act at the same longitudinal distance a."
    )

    st.divider()
    st.subheader("3. Four individual wheel reactions")
    st.write("After adding the tail wheel, the four vertical unknown reactions are:")
    st.latex(r"R_N,\quad R_{M1},\quad R_{M2},\quad R_T")
    st.markdown(
        "- **R_N:** nose wheel reaction.\n"
        "- **R_M1:** first main wheel reaction.\n"
        "- **R_M2:** second main wheel reaction.\n"
        "- **R_T:** additional tail wheel reaction."
    )
    st.info(
        "The two main wheels overlap in a side-view drawing, but their "
        "individual reactions remain separate unknowns unless a symmetry "
        "or equal-load condition is separately established."
    )

    st.divider()
    st.subheader("4. Equations of equilibrium")
    st.write("Vertical force equilibrium:")
    st.latex(r"\sum F_y=0")
    st.latex(r"R_N+R_{M1}+R_{M2}+R_T-W=0")
    st.write("Moment equilibrium about the nose wheel:")
    st.latex(r"\sum M_N=0")
    st.latex(r"aR_{M1}+aR_{M2}+bR_T-x_GW=0")
    st.write("Horizontal force equilibrium:")
    st.latex(r"\sum F_x=0")
    st.write(
        "In this vertical-load model, there are no horizontal applied "
        "forces or horizontal reaction unknowns. Therefore, ΣFx = 0 "
        "does not provide an additional independent equation for the "
        "four vertical wheel reactions."
    )

    st.divider()
    st.subheader("5. Matrix representation")
    st.latex(
        r"""
        \begin{bmatrix}
        1&1&1&1\\
        0&a&a&b
        \end{bmatrix}
        \begin{bmatrix}
        R_N\\R_{M1}\\R_{M2}\\R_T
        \end{bmatrix}
        =
        \begin{bmatrix}
        W\\x_GW
        \end{bmatrix}
        """
    )

    st.divider()
    st.subheader("6. Degree of static indeterminacy")
    k1, k2 = st.columns(2)
    k1.metric("Unknown individual reactions", "4")
    k2.metric("Independent equations", "2")
    st.warning("STATICALLY INDETERMINATE")
    st.latex(r"D_s=4-2=2")
    st.write(
        "There are four unknown individual vertical wheel reactions "
        "but only two independent equilibrium equations. Therefore, "
        "equilibrium alone cannot determine all four reactions."
    )

    st.divider()
    st.subheader("7. If the two main-wheel reactions are combined")
    st.latex(r"R_M=R_{M1}+R_{M2}")
    st.latex(r"R_N+R_M+R_T=W")
    st.latex(r"aR_M+bR_T=x_GW")
    st.write(
        "The grouped model has three unknown resultants and two "
        "independent equations, so its degree of indeterminacy is one. "
        "It still does not reveal how R_M is divided between the two "
        "main wheels."
    )

    st.divider()
    st.subheader("8. Additional information required")
    st.write(
        "To find all individual wheel reactions, the equilibrium "
        "equations must be supplemented by structural information, "
        "such as deformation compatibility, landing-gear stiffness, "
        "material properties, and support displacement relationships."
    )

    st.divider()
    st.subheader("9. Final conclusion")
    st.markdown(
        """
        <div class="info-card">
        <b>Conclusion:</b><br><br>
        Adding a fourth tail wheel introduces another support and changes
        the aircraft's load distribution. In the side-view vertical-load
        model, four individual wheel reactions are unknown, but only two
        independent equilibrium equations are available. The system is
        therefore statically indeterminate to the second degree when the
        four individual reactions are considered. Additional compatibility
        and stiffness information is needed to determine every reaction.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# TAB 3 — DEDICATED FBD AND PNG DOWNLOAD
# ============================================================

with tab3:
    st.header("Free-Body Diagram — Side View")
    st.write(
        "Adjust the geometry to view the four wheel reactions, aircraft "
        "weight, center of gravity, and longitudinal dimensions."
    )
    Wd = st.number_input("Aircraft weight W (N)", min_value=0.01,
                         value=10000.0, step=500.0, key="fbd_W")
    d1, d2 = st.columns(2)
    with d1:
        ad = st.number_input("Nose-to-main distance a (m)", min_value=0.01,
                             value=4.0, step=0.5, key="fbd_a")
    with d2:
        bd = st.number_input("Nose-to-tail distance b (m)", min_value=0.02,
                             value=8.0, step=0.5, key="fbd_b")
    xgd = st.number_input("Nose-to-CG distance xG (m)", min_value=0.0,
                          value=3.0, step=0.5, key="fbd_xg")

    if bd <= ad or xgd > bd:
        st.error("Invalid geometry: require b > a and xG ≤ b.")
    else:
        fbd = plot_side_fbd(Wd, ad, bd, xgd)
        st.pyplot(fbd)
        png_data = figure_png(fbd)
        st.download_button(
            "⬇️ Download FBD as PNG",
            data=png_data,
            file_name="aircraft_free_body_diagram.png",
            mime="image/png",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Force legend")
    legend = pd.DataFrame({
        "Symbol": ["W", "R_N", "R_M1", "R_M2", "R_T"],
        "Meaning": [
            "Aircraft weight", "Nose wheel reaction",
            "First main wheel reaction", "Second main wheel reaction",
            "Additional tail wheel reaction",
        ],
        "Direction": ["Downward", "Upward", "Upward", "Upward", "Upward"],
    })
    st.dataframe(legend, use_container_width=True, hide_index=True)

# ============================================================
# TAB 4 — THEORY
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
    st.dataframe(comparison, use_container_width=True, hide_index=True)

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
