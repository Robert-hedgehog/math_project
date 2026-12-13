import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, convert_xor
import matplotlib.pyplot as plt

st.set_page_config(page_title="РК4 для систем ОДУ", layout="wide", initial_sidebar_state="auto")

st.markdown("""
<style>
@media (min-width: 769px) {
    section[data-testid="stSidebar"] {
        min-width: 430px !important;
        max-width: 430px !important;
        width: 430px !important;
    }
    [data-testid="stSidebarHeader"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }
    [data-testid="stSidebarUserContent"] {
        padding-top: 1.2rem !important;
    }
    .block-container {
        padding-top: 1.6rem !important;
    }
}
@media (max-width: 768px) {
    .block-container {
        padding-top: 2.8rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }
}
header[data-testid="stHeader"] {
    pointer-events: none !important;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] a {
    pointer-events: auto !important;
}
#snow-canvas-v4 {
    pointer-events: none !important;
    touch-action: none !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="popover"] li {
    white-space: normal !important;
    line-height: 1.3 !important;
}
</style>
""", unsafe_allow_html=True)

MODE_FIXED = "Фиксированный шаг h до конца отрезка [t₀, T]"
MODE_ADAPT_K = "Адаптивный шаг (по k₀..k₃: h/3·|k₀−k₁−k₂+k₃|)"
MODE_RUNGE = "Адаптивный шаг (правило Рунге: |yₕ−yₕ/₂|/15)"
MODE_STEADY = "До выхода на стационарный режим (|Δy| < ε)"

PRESETS = {
    "0. Своя система (ввести вручную)": {
        "vars": "x y",
        "eqs": ["", ""],
        "inits": [1.0, 0.0],
        "t0": 0.0,
        "T": 10.0,
        "h": 0.1,
        "mode": MODE_FIXED,
        "desc": "Введите свои переменные и уравнения ниже или выберите готовый пример из списка выше.",
    },
    "1. Основной кейс: Лидокаин": {
        "vars": "x y",
        "eqs": [
            "-(0.066 + 0.024)*x + 0.038*y + 1.5*(1 + sin(0.15*t))",
            "0.066*x - 0.038*y",
        ],
        "inits": [100.0, 0.0],
        "t0": 0.0,
        "T": 120.0,
        "h": 1.0,
        "mode": MODE_FIXED,
        "desc": "Двухкамерная модель распределения лидокаина в крови x(t) и тканях y(t).",
    },
    "2. Линейная система 3-го порядка": {
        "vars": "x y z",
        "eqs": [
            "-2*x + y",
            "x - 2*y + z",
            "y - 2*z + cos(t)",
        ],
        "inits": [1.0, 0.0, 0.0],
        "t0": 0.0,
        "T": 10.0,
        "h": 0.1,
        "mode": MODE_FIXED,
        "desc": "Демонстрация решения произвольной линейной системы 1-го порядка из 3 уравнений.",
    },
    "3. Тест 1: Разрыв / деление на ноль": {
        "vars": "y",
        "eqs": ["1 / (t - 1)"],
        "inits": [0.0],
        "t0": 0.0,
        "T": 2.0,
        "h": 0.1,
        "mode": MODE_FIXED,
        "desc": "Выход за область определения: разрыв второго рода в точке t = 1.",
    },
    "4. Тест 2: Негладкая функция abs()": {
        "vars": "x y",
        "eqs": [
            "-x + 4*abs(y - 2)",
            "-0.5*y + 2",
        ],
        "inits": [0.0, 0.0],
        "t0": 0.0,
        "T": 8.0,
        "h": 0.1,
        "mode": MODE_FIXED,
        "desc": "Нарушение гладкости при y = 2: кривая x(t) резко меняет направление, программа предупреждает, но доводит расчёт.",
    },
    "5. Тест 3: Жёсткая система (неустойчивость)": {
        "vars": "y",
        "eqs": ["-50*y"],
        "inits": [1.0],
        "t0": 0.0,
        "T": 2.0,
        "h": 0.2,
        "mode": MODE_FIXED,
        "desc": "При фиксированном шаге h = 0.2 решение «взрывается» (порог устойчивости h < 0.055). Адаптивный режим сам уменьшит шаг и спасёт решение.",
    },
}


def apply_preset(preset_key: str):
    p = PRESETS[preset_key]
    st.session_state["vars_str"] = p["vars"]
    st.session_state["t0"] = float(p["t0"])
    st.session_state["T_end"] = float(p["T"])
    st.session_state["h_init"] = float(p["h"])
    st.session_state["mode_select"] = p["mode"]
    for i, (eq, val) in enumerate(zip(p["eqs"], p["inits"])):
        st.session_state[f"eq_{i}"] = eq
        st.session_state[f"init_{i}"] = float(val)


def on_preset_change():
    apply_preset(st.session_state["preset_select"])


def fmt_num(val: float) -> str:
    if abs(val) >= 1e5 or (0 < abs(val) < 1e-4):
        return f"{val:.3e}"
    return f"{val:.4f}".rstrip("0").rstrip(".")


def inject_snow():
    components.html("""
    <script>
    (function() {
        const win = window.parent;
        const doc = win.document;
        const old3 = doc.getElementById('snow-canvas-v3');
        if (old3) old3.remove();
        if (doc.getElementById('snow-canvas-v4')) return;
        const canvas = doc.createElement('canvas');
        canvas.id = 'snow-canvas-v4';
        canvas.style.cssText = 'position:fixed;top:0;left:0;width:100vw;height:100vh;pointer-events:none;touch-action:none;z-index:999999;';
        doc.body.appendChild(canvas);
        const ctx = canvas.getContext('2d');
        let w = canvas.width = win.innerWidth;
        let h = canvas.height = win.innerHeight;
        win.addEventListener('resize', () => {
            w = canvas.width = win.innerWidth;
            h = canvas.height = win.innerHeight;
        });
        const count = w < 768 ? 18 : 35;
        const flakes = Array.from({length: count}, () => ({
            x: Math.random() * w,
            y: Math.random() * h,
            size: Math.random() * 8 + 10,
            vy: Math.random() * 25 + 25,
            vx: Math.random() * 16 - 8,
            alpha: Math.random() * 0.4 + 0.3
        }));
        let last = win.performance.now();
        function loop(now) {
            if (!doc.getElementById('snow-canvas-v4')) return;
            const dt = Math.min((now - last) / 1000, 0.05);
            last = now;
            ctx.clearRect(0, 0, w, h);
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            for (const f of flakes) {
                f.y += f.vy * dt;
                f.x += f.vx * dt;
                if (f.y > h + 15) { f.y = -15; f.x = Math.random() * w; }
                if (f.x > w + 15) f.x = -15;
                if (f.x < -15) f.x = w + 15;
                ctx.font = f.size + 'px sans-serif';
                ctx.fillStyle = 'rgba(255, 255, 255, ' + f.alpha + ')';
                ctx.fillText('❄', f.x, f.y);
            }
            win.requestAnimationFrame(loop);
        }
        win.requestAnimationFrame(loop);
    })();
    </script>
    """, height=0)


if "vars_str" not in st.session_state:
    st.session_state["preset_select"] = list(PRESETS.keys())[0]
    apply_preset(st.session_state["preset_select"])

st.markdown("## Решение систем ОДУ методом Рунге — Кутты 4-го порядка")

with st.sidebar:
    st.header("Параметры задачи")
    inject_snow()
    preset_name = st.selectbox(
        "Режим / готовый пример:",
        list(PRESETS.keys()),
        key="preset_select",
        on_change=on_preset_change,
    )
    st.info(PRESETS[preset_name]["desc"])

    vars_raw = st.text_input(
        "Переменные системы (через пробел):",
        key="vars_str",
        placeholder="Например: x y (или y, x y z)",
        help="Независимая переменная времени всегда обозначается как t.",
    )
    var_names = vars_raw.strip().split()

    if not var_names:
        st.info("Укажите хотя бы одну переменную выше (например: x y или y).")
        st.stop()
    if "t" in var_names:
        st.error("Имя 't' зарезервировано для независимой переменной. Выберите другое имя.")
        st.stop()
    if len(set(var_names)) != len(var_names) or not all(v.isidentifier() for v in var_names):
        st.error("Имена переменных должны быть уникальными корректными идентификаторами (например: x y z).")
        st.stop()

    st.markdown("**Правые части и начальные условия:**")
    eq_inputs = []
    init_inputs = []
    placeholders = [
        "Например: -2*x + y + sin(t)",
        "Например: x - 3*y",
    ]
    for i, name in enumerate(var_names):
        if f"eq_{i}" not in st.session_state:
            st.session_state[f"eq_{i}"] = ""
        if f"init_{i}" not in st.session_state:
            st.session_state[f"init_{i}"] = 0.0

        ph = placeholders[i] if i < len(placeholders) else f"Например: -{i + 1}*{name} + t"
        c_eq, c_val = st.columns([2.2, 1.0])
        with c_eq:
            eq_inputs.append(st.text_input(f"d{name}/dt =", key=f"eq_{i}", placeholder=ph))
        with c_val:
            init_inputs.append(st.number_input(f"{name}(t₀) =", key=f"init_{i}", format="%.6g"))

    with st.expander("Доступные функции и синтаксис"):
        st.markdown("""
        Названия функций пишите **строчными буквами** (`sin`, а не `Sin`):
        - **Операции:** `+`, `-`, `*`, `/`, степень `^` или `**`
        - **Степени, корни, логарифмы:**
          - `sqrt(x)` — квадратный корень $\\sqrt{x}$
          - `exp(x)` — экспонента $e^x$
          - `ln(x)` — натуральный логарифм $\\ln x$
          - `log(x, 10)` — десятичный логарифм $\\log_{10} x$
        - **Тригонометрия:** `sin(x)`, `cos(x)`, `tan(x)` (тангенс), `asin(x)`, `acos(x)`, `atan(x)` (арк-функции)
        - **Модуль:** `abs(x)` — $|x|$
        - **Константы и время:** `pi` ($3.14159...$), `e` ($2.71828...$), время — `t`
        """)

    c1, c2, c3 = st.columns(3)
    with c1:
        t0 = st.number_input("Начало t₀:", key="t0", format="%.6g")
    with c2:
        T_end = st.number_input("Конец T:", key="T_end", format="%.6g")
    with c3:
        h_init = st.number_input("Шаг h:", key="h_init", min_value=1e-5, format="%.6g")

    st.divider()
    mode = st.selectbox(
        "Критерий остановки / режим шага:",
        [MODE_FIXED, MODE_ADAPT_K, MODE_RUNGE, MODE_STEADY],
        key="mode_select",
    )

    eps = 0.05
    if mode == MODE_ADAPT_K:
        eps = st.number_input("Допустимая погрешность ε:", value=0.05, min_value=1e-9, format="%.6g")
    elif mode == MODE_RUNGE:
        eps = st.number_input("Допустимая погрешность ε:", value=0.0001, min_value=1e-9, format="%.6g")
    elif mode == MODE_STEADY:
        eps = st.number_input("Порог стационарности ε:", value=0.001, min_value=1e-9, format="%.6g")

    show_euler = st.checkbox("Наложить метод Эйлера (для сравнения точности)", value=False, key="show_euler")


if any(not eq.strip() for eq in eq_inputs):
    st.info("Введите правые части уравнений в панели слева (или выберите готовый пример из списка).")
    st.stop()

t_sym = sp.Symbol("t")
var_syms = [sp.Symbol(v) for v in var_names]
non_smooth_funcs = (sp.Abs, sp.sign, sp.Piecewise, sp.Min, sp.Max, sp.floor, sp.ceiling, sp.Heaviside)

local_dict = {"t": t_sym, "abs": sp.Abs, "e": sp.E, "pi": sp.pi}
for v, sym in zip(var_names, var_syms):
    local_dict[v] = sym

transformations = standard_transformations + (convert_xor,)


def parse_system(eq_list):
    exprs = []
    has_nonsmooth = False
    for eq_text in eq_list:
        expr = parse_expr(eq_text, local_dict=local_dict, transformations=transformations)
        if expr.atoms(*non_smooth_funcs):
            has_nonsmooth = True
        exprs.append(expr)

    raw_func = sp.lambdify((t_sym, *var_syms), exprs, modules=["numpy"])

    def f_vec(t_val, state_vec):
        res = raw_func(t_val, *state_vec)
        if any(isinstance(val, complex) or np.iscomplexobj(val) for val in res):
            raise ValueError("Получено комплексное значение (выход за область определения в ℝ)")
        arr = np.asarray(res, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise FloatingPointError("NaN или Inf в правой части")
        return arr

    return exprs, f_vec, has_nonsmooth


try:
    exprs, f_vec, is_nonsmooth = parse_system(eq_inputs)
except Exception as e:
    st.error(f"Ошибка в синтаксисе формулы: {e}")
    st.stop()

if T_end <= t0:
    st.error("Конец отрезка T должен быть строго больше начала t₀.")
    st.stop()

latex_lines = [
    rf"\frac{{d{sp.latex(sym)}}}{{dt}} = {sp.latex(expr)}, \quad {sp.latex(sym)}({t0:g}) = {val:g}"
    for sym, expr, val in zip(var_syms, exprs, init_inputs)
]
st.latex(r"\begin{cases} " + r" \\ ".join(latex_lines) + r" \end{cases}")

if is_nonsmooth:
    st.warning(
        "**Предупреждение (негладкая правая часть):** в системе присутствует функция с изломом или разрывом производной (`abs`, `sign` и т.п.). "
        "В точках излома нарушается требование гладкости, поэтому теоретический порядок точности $O(h^4)$ не гарантируется. "
        "Расчёт выполнен до конца."
    )


# Один шаг классического метода Рунге — Кутты 4-го порядка (k0..k3)
def rk4_step(f, state, t_val, step_h):
    k0 = f(t_val, state)
    k1 = f(t_val + 0.5 * step_h, state + 0.5 * step_h * k0)
    k2 = f(t_val + 0.5 * step_h, state + 0.5 * step_h * k1)
    k3 = f(t_val + step_h, state + step_h * k2)
    next_state = state + (step_h / 6.0) * (k0 + 2.0 * k1 + 2.0 * k2 + k3)
    if not np.all(np.isfinite(next_state)):
        raise FloatingPointError("NaN/Inf на шаге РК4")
    # Оценка локальной погрешности на шаге по внутренним этапам: E = (h/3)*|k0 - k1 - k2 + k3|
    err_k = float(np.max((step_h / 3.0) * np.abs(k0 - k1 - k2 + k3)))
    return next_state, err_k


t_curr = float(t0)
state_curr = np.array(init_inputs, dtype=float)
h_curr = float(h_init)

records = [{"t": t_curr, "h": h_curr, **{v: state_curr[i] for i, v in enumerate(var_names)}, "E": 0.0}]

stopped_error = None
stopped_info = None
max_steps = 15000
h_min = 1e-5
instability_limit = 1e6

# Включаем перехват деления на ноль и NaN/Inf внутри numpy
with np.errstate(all="raise"):
    if mode == MODE_FIXED:
        total_steps = min(int(np.ceil((T_end - t0) / h_init - 1e-12)), max_steps)
        for step_idx in range(total_steps):
            # Считаем t через умножение номера шага на h, чтобы не копилась ошибка округления float
            t_curr = t0 + step_idx * h_init
            step_h = min(h_init, T_end - t_curr)
            t_next = min(t0 + (step_idx + 1) * h_init, T_end)

            try:
                state_next, err_e = rk4_step(f_vec, state_curr, t_curr, step_h)
            except (ZeroDivisionError, FloatingPointError, ValueError, OverflowError, TypeError):
                stopped_error = (
                    f"**Остановка (разрыв / выход за область определения):** в окрестности шага "
                    f"$t \\in [{fmt_num(t_curr)}, {fmt_num(t_next)}]$ правая часть системы не определена "
                    f"(деление на ноль, корень из отрицательного числа или $\\pm\\infty$)."
                )
                break

            records.append({
                "t": t_next,
                "h": step_h,
                **{v: state_next[i] for i, v in enumerate(var_names)},
                "E": err_e,
            })
            state_curr = state_next

            if np.max(np.abs(state_curr)) > instability_limit:
                stopped_error = (
                    f"**Обнаружена численная неустойчивость!** При $t = {fmt_num(t_next)}$ значения превысили $10^6$ "
                    f"(макс. $|y| = {np.max(np.abs(state_curr)):.2e}$). Рекомендуется уменьшить шаг $h$."
                )
                break

    elif mode == MODE_ADAPT_K:
        step_count = 0
        while t_curr < T_end - 1e-12 and step_count < max_steps:
            step_count += 1
            step_h = min(h_curr, T_end - t_curr)

            try:
                state_next, err_e = rk4_step(f_vec, state_curr, t_curr, step_h)
            except (ZeroDivisionError, FloatingPointError, ValueError, OverflowError, TypeError):
                stopped_error = (
                    f"**Остановка (разрыв / выход за область определения):** в окрестности $t = {fmt_num(t_curr)}$ "
                    f"правая часть системы не определена. Метод остановлен."
                )
                break

            # Если шаг уже сжался до h_min, а ошибка всё равно огромная — значит, впереди разрыв (полюс)
            if err_e > eps:
                if step_h <= h_min * 1.5 and (T_end - t_curr) > h_min * 2:
                    stopped_error = (
                        f"**Остановка (разрыв / асимптота):** при $t \\approx {fmt_num(t_curr)}$ решение уходит в бесконечность "
                        f"или правая часть имеет разрыв (дробление шага не уменьшает ошибку)."
                    )
                    break
                if step_h > h_min:
                    h_curr = max(step_h / 2.0, h_min)
                    continue

            t_next = t_curr + step_h
            state_curr = state_next
            records.append({
                "t": t_next,
                "h": step_h,
                **{v: state_curr[i] for i, v in enumerate(var_names)},
                "E": err_e,
            })
            t_curr = t_next

            # Проверка на потерю устойчивости ("взрыв" решения)
            if np.max(np.abs(state_curr)) > instability_limit:
                stopped_error = (
                    f"**Обнаружена численная неустойчивость!** При $t = {fmt_num(t_next)}$ значения превысили $10^6$. "
                    f"Рекомендуется уменьшить начальный шаг или точность ε."
                )
                break

            # Оценка E ~ O(h^3): при удвоении шага ошибка вырастет в 2^3 = 8 раз, поэтому удваиваем h при 8*E < ε
            if 8.0 * err_e < eps and t_curr < T_end - 1e-12:
                h_curr = step_h * 2.0
            else:
                h_curr = step_h

        if step_count >= max_steps and not stopped_error:
            stopped_info = f"Достигнут лимит вычислений ({max_steps} итераций)."

    elif mode == MODE_RUNGE:
        step_count = 0
        while t_curr < T_end - 1e-12 and step_count < max_steps:
            step_count += 1
            step_h = min(h_curr, T_end - t_curr)

            try:
                # Считаем один шаг длиной h и два шага длиной h/2 для оценки по правилу Рунге
                y_full, _ = rk4_step(f_vec, state_curr, t_curr, step_h)
                y_half1, _ = rk4_step(f_vec, state_curr, t_curr, step_h / 2.0)
                y_half2, _ = rk4_step(f_vec, y_half1, t_curr + step_h / 2.0, step_h / 2.0)
            except (ZeroDivisionError, FloatingPointError, ValueError, OverflowError, TypeError):
                stopped_error = (
                    f"**Остановка (разрыв / выход за область определения):** в окрестности $t = {fmt_num(t_curr)}$ "
                    f"правая часть системы не определена. Метод остановлен."
                )
                break

            # Делим на 2^4 - 1 = 15, так как метод 4-го порядка
            err = float(np.max(np.abs(y_full - y_half2)) / 15.0)
            if err > eps:
                if step_h <= h_min * 1.5 and (T_end - t_curr) > h_min * 2:
                    stopped_error = (
                        f"**Остановка (разрыв / асимптота):** при $t \\approx {fmt_num(t_curr)}$ решение уходит в бесконечность "
                        f"или правая часть имеет разрыв."
                    )
                    break
                if step_h > h_min:
                    h_curr = max(step_h / 2.0, h_min)
                    continue

            t_next = t_curr + step_h
            state_curr = y_half2
            records.append({
                "t": t_next,
                "h": step_h,
                **{v: state_curr[i] for i, v in enumerate(var_names)},
                "E": err,
            })
            t_curr = t_next

            if np.max(np.abs(state_curr)) > instability_limit:
                stopped_error = (
                    f"**Обнаружена численная неустойчивость!** При $t = {fmt_num(t_next)}$ значения превысили $10^6$. "
                    f"Рекомендуется уменьшить начальный шаг или скорректировать модель."
                )
                break

            # Удваиваем шаг, только если ошибка в 32 раза меньше допуска (запас для O(h^5))
            if err < eps / 32.0 and t_curr < T_end - 1e-12:
                h_curr = step_h * 2.0
            else:
                h_curr = step_h

        if step_count >= max_steps and not stopped_error:
            stopped_info = f"Достигнут лимит вычислений ({max_steps} итераций)."

    else:
        total_steps = min(int(np.ceil((T_end - t0) / h_init - 1e-12)), max_steps)
        for step_idx in range(total_steps):
            t_curr = t0 + step_idx * h_init
            step_h = min(h_init, T_end - t_curr)
            t_next = min(t0 + (step_idx + 1) * h_init, T_end)

            try:
                state_next, _ = rk4_step(f_vec, state_curr, t_curr, step_h)
            except (ZeroDivisionError, FloatingPointError, ValueError, OverflowError, TypeError):
                stopped_error = (
                    f"**Остановка (разрыв / выход за область определения):** в окрестности "
                    f"$t = {fmt_num(t_curr)}$ правая часть системы не определена."
                )
                break

            # Проверяем изменение решения между соседними шагами для выхода на стационарный режим
            delta = float(np.max(np.abs(state_next - state_curr)))
            records.append({
                "t": t_next,
                "h": step_h,
                **{v: state_next[i] for i, v in enumerate(var_names)},
                "E": delta,
            })
            state_curr = state_next

            if np.max(np.abs(state_curr)) > instability_limit:
                stopped_error = (
                    f"**Обнаружена численная неустойчивость!** При $t = {fmt_num(t_next)}$ значения превысили $10^6$."
                )
                break

            if step_idx >= 1 and delta < eps:
                stopped_info = (
                    f"Система вышла на **стационарный режим** при $t = {fmt_num(t_next)}$ "
                    f"(максимальное изменение $\\max |\\Delta y| = {delta:.2e} < \\varepsilon$)."
                )
                break

if stopped_error:
    st.error(stopped_error)
if stopped_info:
    st.success(stopped_info)

df = pd.DataFrame(records)

df_euler = None
if show_euler:
    te = float(t0)
    ye = np.array(init_inputs, dtype=float)
    e_records = [{"t": te, **{v: ye[i] for i, v in enumerate(var_names)}}]
    e_steps = min(int(np.ceil((T_end - t0) / h_init - 1e-12)), max_steps)
    with np.errstate(all="ignore"):
        for step_idx in range(e_steps):
            te = t0 + step_idx * h_init
            he = min(h_init, T_end - te)
            te_next = min(t0 + (step_idx + 1) * h_init, T_end)
            try:
                # Явный метод Эйлера 1-го порядка: y_{n+1} = y_n + h * f(t_n, y_n)
                ye_next = ye + he * f_vec(te, ye)
                if not np.all(np.isfinite(ye_next)) or np.max(np.abs(ye_next)) > instability_limit:
                    break
                ye = ye_next
                e_records.append({"t": te_next, **{v: ye[i] for i, v in enumerate(var_names)}})
            except Exception:
                break
    df_euler = pd.DataFrame(e_records)

metric_cols = st.columns(min(len(var_names) + 2, 6))
metric_cols[0].metric("Выполнено шагов", len(df) - 1)
metric_cols[1].metric("Конечное время t", fmt_num(df["t"].iloc[-1]))
for i, v in enumerate(var_names[:4]):
    metric_cols[i + 2].metric(f"Итоговое {v}(T)", fmt_num(df[v].iloc[-1]))

tab_plots, tab_phase, tab_table = st.tabs([
    "Графики по времени",
    "Фазовый портрет",
    "Таблица и экспорт",
])

COLORS = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2"]
show_markers = len(df) <= 150
marker_size = 3.5 if len(df) <= 40 else 2.4


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)


with tab_plots:
    opt1, opt2 = st.columns(2)
    with opt1:
        split_plots = st.checkbox("Отдельные графики для каждой переменной", value=False, key="split_plots")
    with opt2:
        use_log_y = st.checkbox("Логарифмическая шкала |y| (удобно при «взрыве»)", value=False, key="use_log_y")

    if not split_plots:
        fig, ax = plt.subplots(figsize=(10, 4.3), dpi=150)
        for i, v in enumerate(var_names):
            color = COLORS[i % len(COLORS)]
            y_vals = np.abs(df[v]) if use_log_y else df[v]
            marker = "o" if show_markers else None
            ax.plot(df["t"], y_vals, marker=marker, markersize=marker_size, linewidth=2.0, color=color, label=f"{v}(t) — РК4")

            if df_euler is not None and len(df_euler) > 1:
                ey_vals = np.abs(df_euler[v]) if use_log_y else df_euler[v]
                ax.plot(df_euler["t"], ey_vals, "--", linewidth=1.5, color=color, alpha=0.55, label=f"{v}(t) — Эйлер")

        if use_log_y:
            ax.set_yscale("log")
        ax.set_title("Решение системы ОДУ на отрезке [t₀, T]")
        ax.set_xlabel("Время t")
        ax.set_ylabel("|Значение|" if use_log_y else "Значение")
        style_ax(ax)
        ax.legend(frameon=False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        fig, axes = plt.subplots(len(var_names), 1, figsize=(10, 2.9 * len(var_names)), dpi=150, sharex=True)
        if len(var_names) == 1:
            axes = [axes]
        for i, v in enumerate(var_names):
            ax = axes[i]
            color = COLORS[i % len(COLORS)]
            y_vals = np.abs(df[v]) if use_log_y else df[v]
            marker = "o" if show_markers else None
            ax.plot(df["t"], y_vals, marker=marker, markersize=marker_size, linewidth=2.0, color=color, label=f"{v}(t) — РК4")
            if df_euler is not None and len(df_euler) > 1:
                ey_vals = np.abs(df_euler[v]) if use_log_y else df_euler[v]
                ax.plot(df_euler["t"], ey_vals, "--", linewidth=1.5, color=color, alpha=0.55, label=f"{v}(t) — Эйлер")
            if use_log_y:
                ax.set_yscale("log")
            ax.set_ylabel(f"|{v}(t)|" if use_log_y else f"{v}(t)")
            style_ax(ax)
            ax.legend(loc="best", frameon=False)
        axes[-1].set_xlabel("Время t")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if mode in (MODE_ADAPT_K, MODE_RUNGE):
        fig_h, ax_h = plt.subplots(figsize=(10, 2.1), dpi=150)
        ax_h.step(df["t"], df["h"], where="post", color="#7c3aed", linewidth=1.8)
        ax_h.set_title("Автоматическая адаптация шага интегрирования h(t)")
        ax_h.set_xlabel("Время t")
        ax_h.set_ylabel("Шаг h")
        style_ax(ax_h)
        fig_h.tight_layout()
        st.pyplot(fig_h)
        plt.close(fig_h)

with tab_phase:
    if len(var_names) < 2:
        st.info("Фазовый портрет строится для систем от 2 и более уравнений. Сейчас в системе только 1 переменная.")
    else:
        pc1, pc2 = st.columns(2)
        with pc1:
            axis_x = st.selectbox("Ось абсцисс (X):", var_names, index=0)
        with pc2:
            axis_y = st.selectbox("Ось ординат (Y):", var_names, index=1)

        fig_p, ax_p = plt.subplots(figsize=(7.5, 4.8), dpi=150)
        marker = "o" if show_markers else None
        ax_p.plot(df[axis_x], df[axis_y], marker=marker, markersize=marker_size, linewidth=2.0, color="#16a34a", label="Траектория РК4")
        ax_p.scatter([df[axis_x].iloc[0]], [df[axis_y].iloc[0]], color="#dc2626", s=60, zorder=5, label="Старт")
        ax_p.scatter([df[axis_x].iloc[-1]], [df[axis_y].iloc[-1]], color="#111827", s=60, zorder=5, label="Финиш")
        ax_p.set_title(f"Фазовый портрет {axis_y}({axis_x})")
        ax_p.set_xlabel(axis_x)
        ax_p.set_ylabel(axis_y)
        style_ax(ax_p)
        ax_p.legend(frameon=False)
        fig_p.tight_layout()
        st.pyplot(fig_p)
        plt.close(fig_p)

with tab_table:
    st.dataframe(df, width="stretch", height=340)
    csv_data = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Скачать результаты в CSV", data=csv_data, file_name="rk4_results.csv", mime="text/csv")

st.divider()
with st.expander("Справка по методу и формулам"):
    st.markdown("**Классический метод Рунге — Кутты 4-го порядка (RK4)**")
    st.markdown(r"Для системы $\frac{d\mathbf{y}}{dt} = \mathbf{f}(t, \mathbf{y})$ переход от $t_n$ к $t_{n+1} = t_n + h$ вычисляется по 4 наклонам:")
    st.latex(r"\mathbf{k}_0 = \mathbf{f}(t_n, \mathbf{y}_n), \qquad \mathbf{k}_1 = \mathbf{f}\!\left(t_n + \frac{h}{2},\ \mathbf{y}_n + \frac{h}{2}\mathbf{k}_0\right)")
    st.latex(r"\mathbf{k}_2 = \mathbf{f}\!\left(t_n + \frac{h}{2},\ \mathbf{y}_n + \frac{h}{2}\mathbf{k}_1\right), \qquad \mathbf{k}_3 = \mathbf{f}(t_n + h,\ \mathbf{y}_n + h\mathbf{k}_2)")
    st.latex(r"\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{h}{6}(\mathbf{k}_0 + 2\mathbf{k}_1 + 2\mathbf{k}_2 + \mathbf{k}_3)")

    st.markdown("**1. Оценка локальной погрешности по этапам $k_0 \\dots k_3$ (без двойного пересчёта)**")
    st.latex(r"E = \max_i \left( \frac{h}{3} \left| k_{0,i} - k_{1,i} - k_{2,i} + k_{3,i} \right| \right)")
    st.markdown(
        "- Если $E > \\varepsilon$, шаг уменьшается вдвое ($h \\leftarrow h/2$).\n"
        "- Так как $E \\sim O(h^3)$, при $8E < \\varepsilon$ шаг удваивается ($h \\leftarrow 2h$)."
    )

    st.markdown("**2. Классическое правило Рунге (двойной пересчёт)**")
    st.latex(r"\text{err} \approx \frac{\|\mathbf{y}_h - \mathbf{y}_{h/2}\|_\infty}{2^4 - 1} = \frac{\|\mathbf{y}_h - \mathbf{y}_{h/2}\|_\infty}{15}")