import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import io

# ============================================================
# AIRCRAFT LANDING GEAR SOLVER | ENGINEERING STATICS | C5-3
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
BLUE = "#176B87"
TEAL = "#24A19C"
GOLD = "#D6A84B"
LIGHT = "#F1F5F8"
GREEN = "#16845B"
RED = "#C43D3D"
STEEL = "#52758B"

st.markdown("""
<style>
.stApp {
    background: #F1F5F8;
    color: #172B3A;
}
.block-container {
    max-width: 1480px;
    padding-top: 1.4rem;
}
[data-testid="stSidebar"] {
    background: #142B40;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.hero {
    background: linear-gradient(115deg,#142B40,#176B87,#24A19C);
    padding: 26px 30px;
    border-radius: 16px;
    margin-bottom: 18px;
}
.hero h1 {
    color: white !important;
}
.hero p {
    color: #EAF4F7 !important;
}
.info-card, .bilingual {
    background: white;
    border: 1px solid #D8E3E9;
    border-left: 5px solid #24A19C;
    border-radius: 10px;
    padding: 13px 16px;
    margin: 9px 0;
}
.arabic {
    direction: rtl;
    text-align: right;
    color: #38566A;
    margin-top: 7px;
}
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #D8E3E9;
    border-radius: 10px;
    padding: 12px;
}
.stButton button, .stDownloadButton button {
    background: #142B40 !important;
    color: white !important;
    border: 1px solid #24A19C !important;
    border-radius: 9px !important;
    font-weight: 650 !important;
}
.stButton button:hover, .stDownloadButton button:hover {
    background: #176B87 !important;
    color: white !important;
    border-color: #D6A84B !important;
}
.stTabs [aria-selected="true"] {
    color: #176B87 !important;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. BILINGUAL DISPLAY FUNCTIONS
# ============================================================

def bi(en, ar):
    st.markdown(
        f'<div class="bilingual">'
        f'<div>{en}</div>'
        f'<div class="arabic">{ar}</div>'
        f'</div>',
        unsafe_allow_html=True
    )


def bi_card(title_en, body_en, title_ar, body_ar):
    st.markdown(
        f'<div class="info-card">'
        f'<b>{title_en}</b><br>{body_en}'
        f'<div class="arabic"><b>{title_ar}</b><br>{body_ar}</div>'
        f'</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 3. SHARED INPUTS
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

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ============================================================
# 4. MAIN HEADER
# ============================================================

st.markdown("""
<div class="hero">
<h1>✈️ Aircraft Landing Gear Solver</h1>
<p>ENGINEERING STATICS PROJECT | TEXTBOOK PROBLEM C5-3</p>
<p>
Equilibrium • Reaction Forces • Free Body Diagrams • Static Determinacy
</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 5. GLOBAL AIRCRAFT SETTINGS
# ============================================================

with st.expander(
    "⚙️ GLOBAL AIRCRAFT SETTINGS — EDIT HERE | إعدادات الطائرة",
    expanded=True
):

    bi(
        "All tabs use these same values. Changing an input updates the calculations and diagrams.",
        "جميع التبويبات تستخدم القيم نفسها. تغيير أي مدخل يحدّث الحسابات والرسومات."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.number_input(
            "Aircraft Weight W (N)",
            key="weight",
            step=500.0,
            format="%.3f"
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
            key="xg",
            step=0.5,
            format="%.3f"
        )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.number_input(
            "Nose-to-Main Gear Distance a (m)",
            key="a",
            step=0.5,
            format="%.3f"
        )

    with c2:
        st.number_input(
            "Nose-to-Tail Distance b (m)",
            key="b",
            step=0.5,
            format="%.3f"
        )

    with c3:
        st.number_input(
            "Distance Between Main Wheels (m)",
            key="track",
            step=0.5,
            format="%.3f"
        )

    st.number_input(
        "CG Lateral Position yG (m)",
        key="yg",
        step=0.5,
        format="%.3f"
    )


# Read current shared values

W = float(st.session_state.weight)
N = int(st.session_state.support_count)

a = float(st.session_state.a)
b = float(st.session_state.b)
track = float(st.session_state.track)

xg = float(st.session_state.xg)
yg = float(st.session_state.yg)


# ============================================================
# 6. INPUT VALIDATION
# ============================================================

def validate(W, a, b, track, xg, yg):

    errors = []
    warnings = []

    vals = {
        "W": W,
        "a": a,
        "b": b,
        "track": track,
        "xG": xg,
        "yG": yg
    }

    for name, value in vals.items():

        if not np.isfinite(value):

            errors.append((
                f"{name} must be a finite number.",
                f"يجب أن تكون قيمة {name} رقمًا حقيقيًا ومحدودًا."
            ))

    if errors:
        return errors, warnings

    if W <= 0:

        errors.append((
            "Aircraft weight W must be greater than zero.",
            "يجب أن يكون وزن الطائرة أكبر من صفر."
        ))

    if a <= 0:

        errors.append((
            "Distance a must be greater than zero.",
            "يجب أن تكون المسافة a أكبر من صفر."
        ))

    if b <= 0:

        errors.append((
            "Distance b must be greater than zero.",
            "يجب أن تكون المسافة b أكبر من صفر."
        ))

    if track <= 0:

        errors.append((
            "Track width must be greater than zero.",
            "يجب أن تكون المسافة بين العجلتين أكبر من صفر."
        ))

    if b <= a:

        errors.append((
            f"Tail position b ({b:g} m) must be greater than main-gear position a ({a:g} m).",
            f"يجب أن تكون b ({b:g} m) أكبر من a ({a:g} m)، لأن عجلة الذيل تقع خلف العجلات الرئيسية."
        ))

    if xg < 0 or xg > b:

        warnings.append((
            f"CG x-position ({xg:g} m) is outside the nose-to-tail interval [0, {b:g}] m. Check this value.",
            f"موقع مركز الثقل طوليًا ({xg:g} m) خارج المجال من 0 إلى b={b:g} m. تأكد من صحة القيمة."
        ))

    if abs(yg) > track / 2:

        warnings.append((
            f"|yG| ({abs(yg):g} m) is greater than half the wheel track ({track/2:g} m). Negative reactions may occur.",
            f"القيمة المطلقة لـ yG ({abs(yg):g} m) أكبر من نصف المسافة بين العجلتين ({track/2:g} m)، وقد تظهر ردود أفعال سالبة."
        ))

    return errors, warnings


errors, warnings = validate(
    W, a, b, track, xg, yg
)

if errors:

    st.error(
        "Input validation failed | فشل التحقق من المدخلات"
    )

    for en, ar in errors:
        bi(en, ar)

    st.info(
        "Correct these values above. The solver is paused until the geometry is valid.\n\n"
        "صحّح القيم أعلاه. تم إيقاف الحل مؤقتًا حتى تصبح الهندسة صحيحة."
    )

    st.stop()


for en, ar in warnings:

    st.warning(en + "\n\n" + ar)


# ============================================================
# 7. SUPPORT COORDINATES
# ============================================================

def get_supports(n, a, track, b):

    pts = [
        (0.0, 0.0),
        (a, -track / 2),
        (a, track / 2)
    ]

    if n == 4:
        pts.append((b, 0.0))

    return pts


supports = get_supports(
    N, a, track, b
)


# ============================================================
# 8. EQUILIBRIUM MATRIX
# ============================================================

def equilibrium_matrix(weight, xcg, ycg, pts):

    A = np.array([
        [1.0 for p in pts],
        [p[0] for p in pts],
        [p[1] for p in pts]
    ], dtype=float)

    rhs = np.array([
        weight,
        weight * xcg,
        weight * ycg
    ], dtype=float)

    return A, rhs


def analyze(weight, xcg, ycg, pts):

    A, rhs = equilibrium_matrix(
        weight, xcg, ycg, pts
    )

    rank = int(np.linalg.matrix_rank(A))

    rank_aug = int(
        np.linalg.matrix_rank(
            np.column_stack((A, rhs))
        )
    )

    n = len(pts)

    out = {
        "A": A,
        "rhs": rhs,
        "rank": rank,
        "rank_aug": rank_aug,
        "unknowns": n,
        "degree": n - rank,
        "reactions": None
    }

    if rank != rank_aug:

        out["status"] = "inconsistent"

    elif rank == n:

        out["status"] = "unique"
        out["reactions"] = np.linalg.solve(A, rhs)

    else:

        out["status"] = "indeterminate"

    return out


result = analyze(
    W, xg, yg, supports
)


# ============================================================
# 9. SIDE VIEW FREE BODY DIAGRAM
# ============================================================

def plot_side_fbd(weight, a, b, xg, n):

    fig, ax = plt.subplots(figsize=(12, 6))

    ground = 0.35
    body = 2.2

    ax.plot(
        [-1, b + 1],
        [ground, ground],
        color="#34495E",
        linewidth=2.5
    )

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

    ax.plot(
        [-0.8, -1.0],
        [body, body - 0.15],
        color=NAVY,
        linewidth=3
    )

    ax.plot(
        [b + 0.55, b + 0.75],
        [body, body + 0.6],
        color=NAVY,
        linewidth=3
    )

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

    wheels = [
        (0.0, "R_N"),
        (a - 0.13, "R_M1"),
        (a + 0.13, "R_M2")
    ]

    if n == 4:
        wheels.append((b, "R_T"))

    for x, label in wheels:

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

        ax.annotate(
            "",
            xy=(x, body - 0.28),
            xytext=(x, ground + 0.2),
            arrowprops={
                "arrowstyle": "->",
                "color": GREEN,
                "lw": 2.5
            }
        )

        ax.text(
            x, 1.15, label,
            ha="center",
            color=GREEN,
            weight="bold"
        )

        ax.text(
            x, 0.95, "Unknown",
            ha="center",
            color=STEEL,
            fontsize=8
        )

    wl = 0.8 + min(weight / 15000, 0.8)

    ax.annotate(
        "",
        xy=(xg, body - 0.05),
        xytext=(xg, body + wl),
        arrowprops={
            "arrowstyle": "->",
            "color": RED,
            "lw": 3
        }
    )

    ax.text(
        xg + 0.15,
        body + wl,
        f"W = {weight:,.1f} N",
        color=RED,
        weight="bold"
    )

    ax.scatter(
        [xg], [body],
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

    for i, (end, label) in enumerate([
        (a, "a"),
        (b, "b"),
        (xg, "xG")
    ]):

        y = -0.25 - i * 0.35

        ax.annotate(
            "",
            xy=(end, y),
            xytext=(0, y),
            arrowprops={
                "arrowstyle": "<->",
                "color": NAVY
            }
        )

        ax.text(
            end / 2 if end else 0.1,
            y - 0.13,
            label,
            ha="center",
            color=NAVY
        )

    ax.set_title(
        f"{n}-Support Aircraft — Side View",
        color=NAVY,
        weight="bold"
    )

    ax.set_xlabel("Longitudinal Position (m)")
    ax.set_yticks([])

    ax.set_xlim(-1.5, b + 1.3)
    ax.set_ylim(-1.5, 5)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    for s in ["left", "right", "top"]:
        ax.spines[s].set_visible(False)

    fig.tight_layout()

    return fig


# ============================================================
# 10. TOP VIEW
# ============================================================

def plot_top_view(pts, xg, yg, reactions=None):

    fig, ax = plt.subplots(figsize=(9, 5.5))

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    ax.scatter(
        xs, ys,
        s=170,
        marker="s",
        color=BLUE,
        edgecolors=NAVY,
        label="Supports"
    )

    for i, (x, y) in enumerate(pts):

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
        color=GOLD,
        edgecolors=NAVY,
        label="Center of Gravity"
    )

    ax.set_title(
        "Aircraft Landing Gear — Top View",
        color=NAVY,
        weight="bold"
    )

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")

    ax.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    ax.axhline(0, color="gray", linewidth=0.7)
    ax.axvline(0, color="gray", linewidth=0.7)

    ax.set_aspect("equal", adjustable="datalim")
    ax.legend()

    fig.tight_layout()

    return fig


# ============================================================
# 11. APPLICATION TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "⚙️ Landing Gear Solver",
    "📘 Textbook C5-3",
    "📐 Free Body Diagram",
    "📚 Theory & Equations"
])


# ============================================================
# TAB 1 — LANDING GEAR SOLVER
# ============================================================

with tab1:

    st.header("Landing Gear Reaction Solver")

    bi(
        "This page uses the shared aircraft settings above.",
        "تستخدم هذه الصفحة إعدادات الطائرة المشتركة الموجودة في الأعلى."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Aircraft Weight", f"{W:,.2f} N")
    c2.metric("Number of Supports", N)
    c3.metric("Matrix Rank", result["rank"])

    st.subheader("1. Support Coordinates")

    st.dataframe(
        pd.DataFrame({
            "Support": [f"R{i+1}" for i in range(N)],
            "X (m)": [p[0] for p in supports],
            "Y (m)": [p[1] for p in supports]
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("2. Equilibrium Equations")

    st.markdown("**Equation 1: Vertical Force Equilibrium**")

    st.latex(r"\sum F_z=0")
    st.latex(r"\boxed{\sum R_i-W=0}")

    bi(
        "The total upward wheel reactions must equal the aircraft weight.",
        "مجموع ردود الأفعال الرأسية إلى الأعلى يجب أن يساوي وزن الطائرة."
    )

    st.markdown("**Equation 2: Moment Equilibrium About Y-axis**")

    st.latex(r"\sum x_iR_i=Wx_G")

    bi(
        "The reactions balance the moment caused by the longitudinal CG position.",
        "ردود الأفعال توازن العزم الناتج عن الموقع الطولي لمركز الثقل."
    )

    st.markdown("**Equation 3: Moment Equilibrium About X-axis**")

    st.latex(r"\sum y_iR_i=Wy_G")

    bi(
        "This equation balances the side-to-side moment caused by the lateral CG position.",
        "هذه المعادلة توازن العزم الجانبي الناتج عن الموقع العرضي لمركز الثقل."
    )

    st.divider()

    st.subheader("3. Matrix Method")

    bi(
        "The coefficient matrix organizes all unknown reactions into one system.",
        "مصفوفة المعاملات ترتب جميع ردود الأفعال المجهولة ضمن نظام واحد."
    )

    st.latex(r"""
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
    """)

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

        R = result["reactions"]

        st.success(
            "A unique mathematical solution was found. | تم إيجاد حل رياضي وحيد."
        )

        reaction_df = pd.DataFrame({
            "Reaction": [f"R{i+1}" for i in range(N)],
            "Magnitude (N)": R
        })

        st.dataframe(
            reaction_df,
            use_container_width=True,
            hide_index=True
        )

        cols = st.columns(N)

        for i, v in enumerate(R):
            cols[i].metric(
                f"Reaction R{i+1}",
                f"{v:,.3f} N"
            )

        if np.any(R < -1e-7):

            st.warning(
                "At least one reaction is negative. In this simple wheel-contact model, the ground cannot pull a wheel downward. The assumed all-wheels-contact condition is not physically satisfied for this CG position.\n\n"
                "ظهر رد فعل سالب واحد على الأقل. في نموذج التلامس البسيط لا تستطيع الأرض سحب العجلة إلى الأسفل؛ لذلك فإن افتراض بقاء جميع العجلات ملامسة للأرض غير متحقق عند موقع مركز الثقل هذا."
            )

        else:

            st.success(
                "All reactions are non-negative. | جميع ردود الأفعال غير سالبة."
            )

        residual = result["A"] @ R - result["rhs"]

        st.subheader("5. Equilibrium Verification")

        st.latex(r"\text{Residual}=AR-b")

        st.code(
            f"Vertical force residual = {residual[0]:.8g}\n"
            f"Moment Y residual = {residual[1]:.8g}\n"
            f"Moment X residual = {residual[2]:.8g}"
        )

        if np.allclose(
            result["A"] @ R,
            result["rhs"]
        ):

            st.success(
                "All three equilibrium equations are satisfied. | معادلات الاتزان الثلاث محققة."
            )

        st.download_button(
            "Download Reaction Results CSV",
            data=reaction_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="aircraft_reactions.csv",
            mime="text/csv"
        )

    elif result["status"] == "indeterminate":

        st.warning(
            "The system is statically indeterminate. | النظام غير محدد استاتيكيًا."
        )

        st.metric(
            "Degree of Static Indeterminacy",
            result["degree"]
        )

        st.latex(r"D_s=n-\operatorname{rank}(A)")

        st.latex(
            f"D_s={N}-{result['rank']}={result['degree']}"
        )

        if N == 4:

            bi(
                "There are 4 unknown vertical reactions but only 3 independent equilibrium equations in this 3D model. The degree of static indeterminacy is 1. Four supports are not an invalid input.",
                "لدينا 4 ردود أفعال رأسية مجهولة مقابل 3 معادلات اتزان مستقلة فقط في هذا النموذج ثلاثي الأبعاد. درجة عدم التحديد الاستاتيكي تساوي 1. وجود أربع دعامات ليس خطأ في الإدخال."
            )

        st.info(
            "Additional landing-gear stiffness and deformation-compatibility information is required.\n\n"
            "نحتاج إلى معلومات إضافية عن صلابة معدات الهبوط وتوافق التشوهات."
        )

    else:

        st.error(
            "The equilibrium equations are inconsistent for the entered data. | معادلات الاتزان غير متوافقة مع البيانات المدخلة."
        )

        bi(
            "The augmented matrix rank is greater than the coefficient matrix rank. Review the CG coordinates and support geometry.",
            "رتبة المصفوفة الموسعة أكبر من رتبة مصفوفة المعاملات. راجع إحداثيات مركز الثقل وهندسة الدعامات."
        )

    st.divider()

    st.subheader("6. Aircraft Layout — Top View")

    fig = plot_top_view(
        supports, xg, yg, result["reactions"]
    )

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# TAB 2 — TEXTBOOK PROBLEM C5-3
# ============================================================

with tab2:

    st.header("Textbook Problem C5-3")

    bi(
        "Why does the aircraft normally rest on three wheels instead of adding a fourth wheel at the tail?",
        "لماذا ترتكز الطائرة عادةً على ثلاث عجلات بدلًا من إضافة عجلة رابعة عند الذيل؟"
    )

    st.divider()

    st.subheader("1. Engineering Considerations")

    items = [
        (
            "Additional Weight",
            "An extra wheel and its supporting structure increase aircraft weight.",
            "زيادة الوزن",
            "العجلة الإضافية والهيكل الذي يحملها يزيدان وزن الطائرة."
        ),
        (
            "Aerodynamic Drag",
            "Additional external components can increase air resistance.",
            "مقاومة الهواء",
            "قد تزيد المكونات الخارجية الإضافية من مقاومة الهواء."
        ),
        (
            "Cost",
            "More wheels and mechanical components increase manufacturing and maintenance costs.",
            "التكلفة",
            "زيادة العجلات والمكونات الميكانيكية ترفع تكاليف التصنيع والصيانة."
        ),
        (
            "Mechanical Complexity",
            "An extra landing-gear assembly requires more components and connections.",
            "التعقيد الميكانيكي",
            "مجموعة معدات هبوط إضافية تحتاج إلى مكونات ووصلات أكثر."
        ),
        (
            "Retraction Space",
            "An extra wheel may require additional space inside the aircraft.",
            "مساحة الطي",
            "قد تحتاج العجلة الإضافية إلى مساحة أكبر داخل الطائرة عند طي معدات الهبوط."
        ),
        (
            "Load Distribution",
            "An additional support changes how the aircraft load is distributed.",
            "توزيع الأحمال",
            "الدعامة الإضافية تغيّر طريقة توزيع حمل الطائرة على العجلات."
        )
    ]

    for item in items:
        bi_card(*item)

    st.divider()

    st.subheader("2. Three Supports vs Four Supports")

    if N == 3:

        st.success(
            "Current configuration: THREE SUPPORTS | التكوين الحالي: 3 دعامات"
        )

        bi(
            "Three non-collinear supports can provide 3 independent equations for 3 unknown vertical reactions in this 3D model, allowing a unique solution.",
            "ثلاث دعامات غير واقعة على خط واحد يمكن أن توفر 3 معادلات مستقلة لثلاثة ردود أفعال رأسية مجهولة في هذا النموذج، وبالتالي يمكن إيجاد حل وحيد."
        )

    else:

        st.warning(
            "Current configuration: FOUR SUPPORTS | التكوين الحالي: 4 دعامات"
        )

        bi(
            "Four unknown vertical reactions and only 3 independent equations make the 3D model statically indeterminate to degree 1. Four supports are valid as a configuration; equilibrium alone is insufficient.",
            "أربعة ردود أفعال رأسية مجهولة مقابل 3 معادلات مستقلة تجعل النموذج ثلاثي الأبعاد غير محدد استاتيكيًا من الدرجة الأولى. تكوين الأربع دعامات ممكن، لكن معادلات الاتزان وحدها لا تكفي."
        )

    st.divider()

    st.subheader("3. Side View: Two-Dimensional Analysis")

    bi(
        "In side view, the two main wheels share the same longitudinal coordinate. Their combined reaction is the relevant quantity in the 2D moment equation.",
        "في المسقط الجانبي، للعجلتين الرئيسيتين الإحداثي الطولي نفسه. لذلك نستخدم مجموع ردّي فعلهما في معادلة العزم ثنائية الأبعاد."
    )

    st.latex(r"\sum F_y=0")
    st.latex(r"R_N+R_{M1}+R_{M2}+R_T-W=0")

    st.latex(r"\sum M_N=0")

    st.latex(
        r"a(R_{M1}+R_{M2})+bR_T-x_GW=0"
    )

    if N == 4:

        st.latex(r"D_s=4-2=2")

        bi(
            "The side-view model has 4 individual wheel reactions and 2 independent equations. Its degree of static indeterminacy is 2.",
            "يحتوي نموذج المسقط الجانبي على 4 ردود أفعال فردية ومعادلتين مستقلتين؛ لذلك درجة عدم التحديد الاستاتيكي تساوي 2."
        )

    else:

        st.latex(r"D_s=3-2=1")

        bi(
            "If all 3 wheel reactions are treated as separate unknowns in side view, there are 3 unknowns and 2 equations. The side view alone cannot separate the two main-wheel reactions; the 3D model also uses lateral moment equilibrium.",
            "إذا اعتبرنا ردود أفعال العجلات الثلاثة مجاهيل منفصلة في المسقط الجانبي، فلدينا 3 مجاهيل ومعادلتان. لا يستطيع المسقط الجانبي وحده فصل ردّي فعل العجلتين الرئيسيتين؛ بينما يستخدم نموذج 3D أيضًا اتزان العزم الجانبي."
        )

    st.divider()

    st.subheader("4. Meaning of Static Indeterminacy")

    bi(
        "Equilibrium equations do not provide enough independent information to calculate every unknown reaction. Additional stiffness and displacement-compatibility relationships are required.",
        "معادلات الاتزان لا توفر معلومات مستقلة كافية لإيجاد جميع ردود الأفعال المجهولة. نحتاج إلى علاقات إضافية للصلابة وتوافق الإزاحات."
    )

    st.latex(r"D_s=n-\operatorname{rank}(A)")

    st.subheader("5. Additional Information Required")

    bi(
        "Landing-gear stiffness, structural deformation, displacement compatibility, material properties, and load-sharing behavior.",
        "صلابة معدات الهبوط، والتشوه الإنشائي، وتوافق الإزاحات، وخواص المواد، وكيفية توزيع الحمل بين الدعامات."
    )

    st.divider()

    bi_card(
        "Final engineering conclusion",
        "A fourth tail wheel increases the number of unknown reactions. The 2D side-view model has 4 unknowns and 2 independent equations (degree 2); the 3D vertical-reaction model has 4 unknowns and 3 independent equations (degree 1). An extra wheel may also increase weight, cost, complexity, and drag.",
        "الاستنتاج الهندسي النهائي",
        "إضافة عجلة رابعة عند الذيل تزيد عدد ردود الأفعال المجهولة. في نموذج المسقط الجانبي 2D لدينا 4 مجاهيل ومعادلتان مستقلتان (الدرجة 2)، وفي نموذج ردود الأفعال الرأسي 3D لدينا 4 مجاهيل و3 معادلات مستقلة (الدرجة 1). وقد تزيد العجلة الإضافية الوزن والتكلفة والتعقيد ومقاومة الهواء."
    )


# ============================================================
# TAB 3 — FREE BODY DIAGRAM
# ============================================================

with tab3:

    st.header("Interactive Free Body Diagram")

    bi(
        "These diagrams use the same shared aircraft settings as the solver and textbook tabs.",
        "تستخدم هذه الرسومات إعدادات الطائرة المشتركة نفسها الموجودة في تبويبي الحل والسؤال الكتابي."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Weight", f"{W:,.2f} N")
    c2.metric("Supports", N)
    c3.metric("CG Position xG", f"{xg:.2f} m")

    st.divider()

    st.subheader("Side View — 2D")

    fig = plot_side_fbd(W, a, b, xg, N)

    st.pyplot(fig)

    buf = io.BytesIO()

    fig.savefig(
        buf,
        format="png",
        dpi=220,
        bbox_inches="tight"
    )

    buf.seek(0)

    st.download_button(
        "Download Side View PNG",
        data=buf.getvalue(),
        file_name=f"aircraft_{N}_supports_side_view.png",
        mime="image/png"
    )

    plt.close(fig)

    st.divider()

    st.subheader("Top View — 3D Support Layout")

    fig = plot_top_view(
        supports, xg, yg, result["reactions"]
    )

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Force Legend")

    legend = [
        ["W", "Aircraft weight", "Downward / إلى الأسفل"],
        ["R_N", "Nose wheel reaction", "Upward / إلى الأعلى"],
        ["R_M1", "First main wheel reaction", "Upward / إلى الأعلى"],
        ["R_M2", "Second main wheel reaction", "Upward / إلى الأعلى"]
    ]

    if N == 4:

        legend.append([
            "R_T",
            "Tail wheel reaction",
            "Upward / إلى الأعلى"
        ])

    st.dataframe(
        pd.DataFrame(
            legend,
            columns=["Symbol", "Meaning", "Direction"]
        ),
        use_container_width=True,
        hide_index=True
    )

    bi(
        "Green arrows represent unknown upward support reactions. Numerical magnitudes are available only when the 3D model has a unique solution.",
        "الأسهم الخضراء تمثل ردود أفعال الدعامات المجهولة والمتجهة إلى الأعلى. تظهر القيم العددية فقط عندما يكون للنموذج ثلاثي الأبعاد حل وحيد."
    )


# ============================================================
# TAB 4 — THEORY AND EQUATIONS
# ============================================================

with tab4:

    st.header("Statics Theory — Explained From Zero")

    bi(
        "This section explains the basic statics concepts used in this application.",
        "هذا القسم يشرح المفاهيم الأساسية في الاستاتيكا المستخدمة في التطبيق."
    )

    st.subheader("1. What is a Free Body Diagram?")

    bi(
        "An FBD isolates an object and shows all external forces. For the aircraft, weight acts downward and ground reactions act upward.",
        "مخطط الجسم الحر يعزل الجسم ويوضح القوى الخارجية المؤثرة عليه. بالنسبة للطائرة، يؤثر الوزن إلى الأسفل وردود أفعال الأرض إلى الأعلى."
    )

    st.subheader("2. What is Equilibrium?")

    bi(
        "Equilibrium means no linear acceleration and no angular acceleration.",
        "الاتزان يعني عدم وجود تسارع خطي أو تسارع زاوي."
    )

    st.latex(r"\sum \vec{F}=0")
    st.latex(r"\sum \vec{M}=0")

    st.subheader("3. What is a Reaction Force?")

    bi(
        "A support reaction is the force exerted by the ground on a wheel. Its magnitude is unknown initially, so it is represented by R.",
        "رد فعل الدعامة هو القوة التي تؤثر بها الأرض على العجلة. مقدارها غير معروف في البداية، لذلك نرمز لها بالحرف R."
    )

    st.subheader("4. The Three Equilibrium Equations")

    with st.expander("Equation 1 — Vertical Force | القوة الرأسية"):

        st.latex(r"\sum F_z=0")
        st.latex(r"\sum R_i=W")

        bi(
            "The total upward reactions balance the downward weight.",
            "مجموع ردود الأفعال إلى الأعلى يوازن الوزن المتجه إلى الأسفل."
        )

    with st.expander("Equation 2 — Moment About Y | العزم حول Y"):

        st.latex(r"\sum x_iR_i=Wx_G")

        bi(
            "This balances moments associated with longitudinal distances from the nose reference point.",
            "توازن هذه المعادلة العزوم المرتبطة بالمسافات الطولية من نقطة المرجع عند المقدمة."
        )

    with st.expander("Equation 3 — Moment About X | العزم حول X"):

        st.latex(r"\sum y_iR_i=Wy_G")

        bi(
            "This balances lateral moments caused by the side-to-side CG position.",
            "توازن هذه المعادلة العزوم الجانبية الناتجة عن موقع مركز الثقل عرضيًا."
        )

    st.subheader("5. What is Static Determinacy?")

    bi(
        "It describes whether independent equilibrium equations are sufficient to find all unknown reactions uniquely.",
        "يوضح ما إذا كانت معادلات الاتزان المستقلة كافية لإيجاد جميع ردود الأفعال المجهولة بشكل وحيد."
    )

    st.latex(r"D_s=n-\operatorname{rank}(A)")

    bi(
        "n is the number of unknown reactions. rank(A) is the number of independent equations in the coefficient matrix.",
        "n هو عدد ردود الأفعال المجهولة، وrank(A) هي رتبة مصفوفة المعاملات وتمثل عدد المعادلات المستقلة."
    )

    st.subheader("6. Determinate vs Indeterminate")

    bi_card(
        "Statically Determinate",
        "The independent equilibrium equations are sufficient to calculate every unknown reaction uniquely.",
        "محدد استاتيكيًا",
        "معادلات الاتزان المستقلة كافية لإيجاد كل ردود الأفعال المجهولة بشكل وحيد."
    )

    bi_card(
        "Statically Indeterminate",
        "There are more unknown reactions than independent equilibrium information. Additional deformation and stiffness relationships are needed.",
        "غير محدد استاتيكيًا",
        "عدد ردود الأفعال المجهولة أكبر من معلومات الاتزان المستقلة؛ لذلك نحتاج إلى علاقات إضافية للتشوه والصلابة."
    )

    st.subheader("7. Why Does the Analysis Depend on 2D or 3D?")

    bi(
        "The 3D vertical-reaction model uses vertical force equilibrium and moments about X and Y. The 2D side-view model has two useful independent equations for vertical reactions: vertical force and moment.",
        "يستخدم نموذج ردود الأفعال الرأسية ثلاثي الأبعاد اتزان القوة الرأسية والعزوم حول X وY. أما نموذج المسقط الجانبي ثنائي الأبعاد فيمتلك معادلتين مستقلتين مفيدتين لردود الأفعال الرأسية: القوة الرأسية والعزم."
    )

    st.subheader("8. Current Model Summary")

    st.dataframe(
        pd.DataFrame({
            "Parameter": [
                "Number of supports",
                "Aircraft weight (N)",
                "CG x-position (m)",
                "CG y-position (m)",
                "Main gear position a (m)",
                "Tail position b (m)",
                "Track width (m)",
                "Matrix rank",
                "Degree of indeterminacy"
            ],
            "Current value": [
                f"{N}",
                f"{W:,.3f}",
                f"{xg:.3f}",
                f"{yg:.3f}",
                f"{a:.3f}",
                f"{b:.3f}",
                f"{track:.3f}",
                f"{result['rank']}",
                f"{result['degree']}"
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("9. Engineering Assumptions")

    bi(
        "The model assumes a rigid aircraft in static equilibrium, vertical wheel reactions, level ground, weight acting at the CG, and wheel-ground contact. Real landing gear may require structural, dynamic, and contact analysis.",
        "يفترض النموذج أن الطائرة جسم صلب وفي اتزان استاتيكي، وردود الأفعال رأسية، والأرض مستوية، والوزن يؤثر عند مركز الثقل، والعجلات ملامسة للأرض. قد تحتاج معدات الهبوط الحقيقية إلى تحليل إنشائي وديناميكي وتحليل للتلامس."
    )


# ============================================================
# 12. FOOTER
# ============================================================

st.markdown("""
<hr>
<div style="text-align:center;color:#52758B;padding:15px">
<b>Aircraft Landing Gear Solver</b><br>
Engineering Statics | Mechanical Engineering<br>
Textbook Problem C5-3
</div>
""", unsafe_allow_html=True)
