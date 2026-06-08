"""
Teoria das Filas — Otimização II (Inatel)
Implementação dos modelos M/M/s em Streamlit.
"""

import math
import streamlit as st

# ──────────────────────────────────────────────
# Configuração da página
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Teoria das Filas — Otimização II",
    page_icon="🔢",
    layout="wide",
)

# ──────────────────────────────────────────────
# Estilos
# ──────────────────────────────────────────────
st.markdown("""
<style>
    .resultado-card {
        background: #f0f4f8;
        border-left: 4px solid #2196F3;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 6px 0;
        font-size: 15px;
    }
    .resultado-label {
        color: #555;
        font-size: 13px;
        margin-bottom: 2px;
    }
    .resultado-valor {
        color: #1a237e;
        font-size: 22px;
        font-weight: 700;
    }
    .erro-card {
        background: #fff3f3;
        border-left: 4px solid #e53935;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 6px 0;
    }
    .secao-titulo {
        font-size: 17px;
        font-weight: 600;
        color: #1a237e;
        margin-top: 18px;
        margin-bottom: 4px;
        border-bottom: 1px solid #c5cae9;
        padding-bottom: 4px;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Funções auxiliares de exibição
# ──────────────────────────────────────────────
def card(label: str, valor, unidade: str = ""):
    if isinstance(valor, float):
        valor_str = f"{valor:.4f}"
    else:
        valor_str = str(valor)
    st.markdown(
        f"""<div class="resultado-card">
            <div class="resultado-label">{label}</div>
            <div class="resultado-valor">{valor_str} {unidade}</div>
        </div>""",
        unsafe_allow_html=True,
    )

def secao(titulo: str):
    st.markdown(f'<div class="secao-titulo">{titulo}</div>', unsafe_allow_html=True)

def erro(msg: str):
    st.markdown(f'<div class="erro-card">⚠️ {msg}</div>', unsafe_allow_html=True)

def tabela_pn(pn_list, max_n=None):
    """Exibe tabela P(n) horizontal para os primeiros estados."""
    n_show = min(len(pn_list), 12) if max_n is None else min(len(pn_list), max_n, 12)
    secao(f"Distribuição P(n) — primeiros {n_show} estados")
    cols = st.columns(n_show)
    for i in range(n_show):
        cols[i].metric(label=f"n = {i}", value=f"{pn_list[i]:.4f}")


# ══════════════════════════════════════════════
# MODELO M/M/1
# ══════════════════════════════════════════════
def pagina_mm1():
    st.header("Modelo M/M/1")
    st.caption("1 fila · 1 canal · chegadas Poisson · atendimento exponencial · população infinita")

    col1, col2 = st.columns(2)
    with col1:
        lam = st.number_input("Taxa de chegada λ", min_value=0.001, value=3.0, step=0.1, format="%.3f")
        mu  = st.number_input("Taxa de atendimento μ", min_value=0.001, value=4.0, step=0.1, format="%.3f")
    with col2:
        t_W  = st.number_input("t para P(W > t)", min_value=0.0, value=1.0, step=0.1, format="%.3f")
        t_Wq = st.number_input("t para P(Wq > t)", min_value=0.0, value=1.0, step=0.1, format="%.3f")
        r    = st.number_input("r para P(n > r)", min_value=0, value=2, step=1)
    st.divider()

    if lam >= mu:
        erro("Condição de estabilidade violada: λ deve ser menor que μ.")
        return

    rho = lam / mu
    P0  = 1 - rho
    L   = lam / (mu - lam)
    Lq  = lam**2 / (mu * (mu - lam))
    W   = 1 / (mu - lam)
    Wq  = lam / (mu * (mu - lam))
    P_maior_r  = rho ** (int(r) + 1)
    P_W_gt_t   = math.exp(-mu * (1 - rho) * t_W)
    P_Wq_gt_t  = rho * math.exp(-mu * (1 - rho) * t_Wq)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        secao("Utilização")
        card("Taxa de ocupação ρ = λ/μ", rho)
        card("P(sistema ocioso) = P(n=0)", P0)
        card(f"P(n > {int(r)})", P_maior_r)
    with col_b:
        secao("Clientes no sistema / fila")
        card("L — Nº médio no sistema", L, "clientes")
        card("Lq — Nº médio na fila", Lq, "clientes")
        secao("Tempos médios")
        card("W — Tempo médio no sistema", W, "u.t.")
        card("Wq — Tempo médio na fila", Wq, "u.t.")
    with col_c:
        secao("Probabilidades de espera")
        card(f"P(W > {t_W})", P_W_gt_t)
        card(f"P(Wq > {t_Wq})", P_Wq_gt_t)
        secao("Relações de Little")
        card("L = λ · W", lam * W)
        card("Lq = λ · Wq", lam * Wq)

    st.divider()
    pn_list = [(1 - rho) * rho**n for n in range(12)]
    tabela_pn(pn_list)


# ══════════════════════════════════════════════
# MODELO M/M/s > 1
# ══════════════════════════════════════════════
def _P0_mms(lam, mu, s):
    r = lam / mu
    soma = sum((r**n) / math.factorial(n) for n in range(s))
    ultimo = (r**s) / (math.factorial(s) * (1 - lam / (s * mu)))
    return 1.0 / (soma + ultimo)

def _Pn_mms(lam, mu, s, n, P0):
    r = lam / mu
    if n <= s:
        return (r**n / math.factorial(n)) * P0
    else:
        return (r**n / (math.factorial(s) * s**(n - s))) * P0

def pagina_mms():
    st.header("Modelo M/M/s  (s > 1)")
    st.caption("1 fila · s canais paralelos · chegadas Poisson · atendimento exponencial · população infinita")

    col1, col2 = st.columns(2)
    with col1:
        lam = st.number_input("Taxa de chegada λ", min_value=0.001, value=30.0, step=0.5, format="%.3f", key="mms_lam")
        mu  = st.number_input("Taxa de atendimento μ por canal", min_value=0.001, value=20.0, step=0.5, format="%.3f", key="mms_mu")
        s   = int(st.number_input("Número de canais s", min_value=2, value=2, step=1, key="mms_s"))
    with col2:
        t_W  = st.number_input("t para P(W > t)", min_value=0.0, value=0.2, step=0.01, format="%.4f", key="mms_tW")
        t_Wq = st.number_input("t para P(Wq > t)", min_value=0.0, value=0.1, step=0.01, format="%.4f", key="mms_tWq")
        n_p  = int(st.number_input("n para P(n)", min_value=0, value=3, step=1, key="mms_n"))
    st.divider()

    if lam >= s * mu:
        erro(f"Condição de estabilidade violada: λ deve ser menor que s·μ = {s*mu:.3f}.")
        return

    rho = lam / (s * mu)
    P0  = _P0_mms(lam, mu, s)
    Lq  = (P0 * (lam/mu)**s * rho) / (math.factorial(s) * (1 - rho)**2)
    Wq  = Lq / lam
    L   = Lq + lam / mu
    W   = L / lam
    P_Wq_eq0 = sum(_Pn_mms(lam, mu, s, n, P0) for n in range(s))
    P_Wq_gt_t = (1 - P_Wq_eq0) * math.exp(-s * mu * (1 - rho) * t_Wq)
    inner = (1 - math.exp(-mu * t_W * (s - 1 - lam/mu))) / (s - 1 - lam/mu) if abs(s - 1 - lam/mu) > 1e-9 else mu * t_W
    P_W_gt_t = math.exp(-mu * t_W) * (1 + (P0 * (lam/mu)**s) / (math.factorial(s) * (1 - rho)) * inner)
    P_W_gt_t = max(0.0, min(1.0, P_W_gt_t))
    Pn_val = _Pn_mms(lam, mu, s, n_p, P0)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        secao("Utilização")
        card("Taxa de ocupação ρ = λ/(s·μ)", rho)
        card("P0 — Sistema vazio", P0)
        card("P(Wq = 0) — não espera na fila", P_Wq_eq0)
        card(f"P(n = {n_p})", Pn_val)
    with col_b:
        secao("Clientes no sistema / fila")
        card("L — Nº médio no sistema", L, "clientes")
        card("Lq — Nº médio na fila", Lq, "clientes")
        secao("Tempos médios")
        card("W — Tempo médio no sistema", W, "u.t.")
        card("Wq — Tempo médio na fila", Wq, "u.t.")
    with col_c:
        secao("Probabilidades de espera")
        card(f"P(W > {t_W})", P_W_gt_t)
        card(f"P(Wq > {t_Wq})", P_Wq_gt_t)
        secao("Relações de Little")
        card("L = λ · W", lam * W)
        card("Lq = λ · Wq", lam * Wq)

    st.divider()
    pn_list = [_Pn_mms(lam, mu, s, n, P0) for n in range(12)]
    tabela_pn(pn_list)


# ══════════════════════════════════════════════
# MODELO M/M/1/K
# ══════════════════════════════════════════════
def pagina_mm1k():
    st.header("Modelo M/M/1/K")
    st.caption("1 fila · 1 canal · capacidade máxima K no sistema · chegadas bloqueadas quando sistema cheio")

    col1, col2 = st.columns(2)
    with col1:
        lam = st.number_input("Taxa de chegada λ", min_value=0.001, value=3.0, step=0.1, format="%.3f", key="mm1k_lam")
        mu  = st.number_input("Taxa de atendimento μ", min_value=0.001, value=4.0, step=0.1, format="%.3f", key="mm1k_mu")
    with col2:
        K   = int(st.number_input("Capacidade máxima K", min_value=1, value=5, step=1, key="mm1k_K"))
        n_p = int(st.number_input("n para P(n)", min_value=0, value=4, step=1, key="mm1k_n"))
    st.divider()

    rho = lam / mu
    if abs(rho - 1.0) < 1e-9:
        P0 = 1.0 / (K + 1)
    else:
        P0 = (1 - rho) / (1 - rho**(K + 1))

    def Pn(n):
        return P0 * rho**n if 0 <= n <= K else 0.0

    PK      = Pn(K)
    lam_bar = lam * (1 - PK)
    L       = rho / (1 - rho) - (K + 1) * rho**(K + 1) / (1 - rho**(K + 1)) if abs(rho - 1) > 1e-9 else K / 2.0
    Lq      = L - (1 - P0)
    W       = L / lam_bar
    Wq      = Lq / lam_bar
    Pn_val  = Pn(n_p)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        secao("Utilização")
        card("ρ = λ/μ", rho)
        card("P0 — Sistema vazio", P0)
        card(f"PK — Sistema cheio (n={K})", PK)
        card("λ̄ — Taxa efetiva de chegada", lam_bar, "clientes/u.t.")
        card(f"P(n = {n_p})", Pn_val)
    with col_b:
        secao("Clientes no sistema / fila")
        card("L — Nº médio no sistema", L, "clientes")
        card("Lq — Nº médio na fila", Lq, "clientes")
        secao("Tempos médios (com λ̄)")
        card("W — Tempo médio no sistema", W, "u.t.")
        card("Wq — Tempo médio na fila", Wq, "u.t.")
    with col_c:
        secao("Relações de Little (verificação)")
        card("L = λ̄ · W", lam_bar * W)
        card("Lq = λ̄ · Wq", lam_bar * Wq)

    st.divider()
    pn_list = [Pn(n) for n in range(K + 1)]
    tabela_pn(pn_list, max_n=K + 1)


# ══════════════════════════════════════════════
# MODELO M/M/s/K
# ══════════════════════════════════════════════
def _P0_mmsk(lam, mu, s, K):
    r = lam / mu
    soma1 = sum((r**n) / math.factorial(n) for n in range(s + 1))
    soma2 = (r**s / math.factorial(s)) * sum((lam / (s * mu))**(n - s) for n in range(s + 1, K + 1))
    return 1.0 / (soma1 + soma2)

def _Pn_mmsk(lam, mu, s, K, n, P0):
    r = lam / mu
    if n <= s:
        return (r**n / math.factorial(n)) * P0
    elif n <= K:
        return (r**n / (math.factorial(s) * s**(n - s))) * P0
    return 0.0

def pagina_mmsk():
    st.header("Modelo M/M/s/K")
    st.caption("1 fila · s canais · capacidade máxima K · chegadas bloqueadas quando sistema cheio")

    col1, col2 = st.columns(2)
    with col1:
        lam = st.number_input("Taxa de chegada λ", min_value=0.001, value=1.0, step=0.1, format="%.3f", key="mmsk_lam")
        mu  = st.number_input("Taxa de atendimento μ por canal", min_value=0.001, value=1/6, step=0.01, format="%.4f", key="mmsk_mu")
        s   = int(st.number_input("Número de canais s", min_value=2, value=3, step=1, key="mmsk_s"))
    with col2:
        K   = int(st.number_input("Capacidade máxima K (≥ s)", min_value=2, value=7, step=1, key="mmsk_K"))
        n_p = int(st.number_input("n para P(n)", min_value=0, value=5, step=1, key="mmsk_n"))
    st.divider()

    if K < s:
        erro("K deve ser maior ou igual a s.")
        return

    rho = lam / (s * mu)
    P0  = _P0_mmsk(lam, mu, s, K)
    Pn_list = [_Pn_mmsk(lam, mu, s, K, n, P0) for n in range(K + 1)]
    PK      = Pn_list[K]
    lam_bar = lam * (1 - PK)

    Lq = (P0 * (lam/mu)**s * rho) / (math.factorial(s) * (1 - rho)**2) * \
         (1 - rho**(K - s) - (K - s) * rho**(K - s) * (1 - rho))
    sum_nPn  = sum(n * Pn_list[n] for n in range(s))
    sum_Pn_s = sum(Pn_list[n] for n in range(s))
    L  = sum_nPn + Lq + s * (1 - sum_Pn_s)
    W  = L / lam_bar
    Wq = Lq / lam_bar
    Pn_val = Pn_list[n_p] if n_p <= K else 0.0

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        secao("Utilização")
        card("ρ = λ/(s·μ)", rho)
        card("P0 — Sistema vazio", P0)
        card(f"PK — Sistema cheio (n={K})", PK)
        card("λ̄ — Taxa efetiva", lam_bar, "clientes/u.t.")
        card(f"P(n = {n_p})", Pn_val)
    with col_b:
        secao("Clientes no sistema / fila")
        card("L — Nº médio no sistema", L, "clientes")
        card("Lq — Nº médio na fila", Lq, "clientes")
        secao("Tempos médios")
        card("W — Tempo médio no sistema", W, "u.t.")
        card("Wq — Tempo médio na fila", Wq, "u.t.")
    with col_c:
        secao("Bloqueio")
        card("Prob. de bloqueio = PK", PK)
        card("Clientes bloqueados / u.t.", lam * PK, "clientes/u.t.")
        secao("Relações de Little")
        card("L = λ̄ · W", lam_bar * W)
        card("Lq = λ̄ · Wq", lam_bar * Wq)

    st.divider()
    tabela_pn(Pn_list, max_n=K + 1)


# ══════════════════════════════════════════════
# MODELO M/M/1/N  (população finita)
# ══════════════════════════════════════════════
def _P0_mm1n(lam, mu, N):
    r = lam / mu
    return 1.0 / sum(math.factorial(N) / math.factorial(N - n) * r**n for n in range(N + 1))

def _Pn_mm1n(lam, mu, N, n, P0):
    r = lam / mu
    if 0 <= n <= N:
        return math.factorial(N) / math.factorial(N - n) * r**n * P0
    return 0.0

def pagina_mm1n():
    st.header("Modelo M/M/1/N  (população finita)")
    st.caption("1 fila · 1 canal · população finita N · taxa de chegada depende do estado")

    col1, col2 = st.columns(2)
    with col1:
        lam = st.number_input("Taxa de chegada por cliente λ", min_value=0.0001, value=1/30, step=0.001, format="%.5f", key="mm1n_lam")
        mu  = st.number_input("Taxa de atendimento μ", min_value=0.0001, value=1/3, step=0.01, format="%.5f", key="mm1n_mu")
    with col2:
        N   = int(st.number_input("Tamanho da população N", min_value=1, value=5, step=1, key="mm1n_N"))
        n_p = int(st.number_input("n para P(n)", min_value=0, value=1, step=1, key="mm1n_n"))
    st.divider()

    P0     = _P0_mm1n(lam, mu, N)
    Pn_list= [_Pn_mm1n(lam, mu, N, n, P0) for n in range(N + 1)]
    L      = N - (mu / lam) * (1 - P0)
    Lq     = N - ((lam + mu) / lam) * (1 - P0)
    lam_bar= lam * (N - L)
    W      = L / lam_bar
    Wq     = Lq / lam_bar
    n_oper = N - L
    Pn_val = Pn_list[n_p] if n_p <= N else 0.0

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        secao("Estado do sistema")
        card("P0 — Sistema ocioso", P0)
        card("% tempo ocioso do servidor", P0)
        card(f"P(n = {n_p})", Pn_val)
        card("Unidades operacionais (N − L)", n_oper, "unidades")
    with col_b:
        secao("Clientes no sistema / fila")
        card("L — Nº médio no sistema", L, "clientes")
        card("Lq — Nº médio na fila", Lq, "clientes")
        secao("Tempos médios")
        card("W — Tempo médio no sistema", W, "u.t.")
        card("Wq — Tempo médio na fila", Wq, "u.t.")
    with col_c:
        secao("Taxa efetiva")
        card("λ̄ = λ(N − L)", lam_bar, "clientes/u.t.")
        secao("Relações de Little")
        card("L = λ̄ · W", lam_bar * W)
        card("Lq = λ̄ · Wq", lam_bar * Wq)

    st.divider()
    tabela_pn(Pn_list, max_n=N + 1)


# ══════════════════════════════════════════════
# MODELO M/M/s/N  (população finita, multicanal)
# ══════════════════════════════════════════════
def _P0_mmsn(lam, mu, s, N):
    r = lam / mu
    soma1 = sum(math.factorial(N) / (math.factorial(N - n) * math.factorial(n)) * r**n for n in range(s))
    soma2 = sum(math.factorial(N) / (math.factorial(N - n) * math.factorial(s) * s**(n - s)) * r**n for n in range(s, N + 1))
    return 1.0 / (soma1 + soma2)

def _Pn_mmsn(lam, mu, s, N, n, P0):
    r = lam / mu
    if n < s:
        return math.factorial(N) / (math.factorial(N - n) * math.factorial(n)) * r**n * P0
    elif n <= N:
        return math.factorial(N) / (math.factorial(N - n) * math.factorial(s) * s**(n - s)) * r**n * P0
    return 0.0

def pagina_mmsn():
    st.header("Modelo M/M/s/N  (população finita, multicanal)")
    st.caption("1 fila · s canais · população finita N · taxa de chegada depende do estado")

    col1, col2 = st.columns(2)
    with col1:
        lam = st.number_input("Taxa de chegada por cliente λ", min_value=0.0001, value=1/30, step=0.001, format="%.5f", key="mmsn_lam")
        mu  = st.number_input("Taxa de atendimento μ por canal", min_value=0.0001, value=1/3, step=0.01, format="%.5f", key="mmsn_mu")
        s   = int(st.number_input("Número de canais s", min_value=2, value=2, step=1, key="mmsn_s"))
    with col2:
        N   = int(st.number_input("Tamanho da população N", min_value=2, value=5, step=1, key="mmsn_N"))
        n_p = int(st.number_input("n para P(n)", min_value=0, value=1, step=1, key="mmsn_n"))
    st.divider()

    if s > N:
        erro("Número de canais s não pode ser maior que a população N.")
        return

    P0     = _P0_mmsn(lam, mu, s, N)
    Pn_list= [_Pn_mmsn(lam, mu, s, N, n, P0) for n in range(N + 1)]
    L      = sum(n * Pn_list[n] for n in range(N + 1))
    lam_bar= lam * (N - L)
    Lq     = L - (lam / mu) * (N - L)
    W      = L / lam_bar
    Wq     = Lq / lam_bar
    n_oper = N - L
    # % ocioso = P(pelo menos 1 servidor livre) = soma P(n) para n < s
    pct_ocioso = sum(Pn_list[n] for n in range(s))
    Pn_val = Pn_list[n_p] if n_p <= N else 0.0

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        secao("Estado do sistema")
        card("P0 — Sistema vazio", P0)
        card("% ocioso (pelo menos 1 servidor livre)", pct_ocioso)
        card(f"P(n = {n_p})", Pn_val)
        card("Unidades operacionais (N − L)", n_oper, "unidades")
    with col_b:
        secao("Clientes no sistema / fila")
        card("L — Nº médio no sistema", L, "clientes")
        card("Lq — Nº médio na fila", Lq, "clientes")
        secao("Tempos médios")
        card("W — Tempo médio no sistema", W, "u.t.")
        card("Wq — Tempo médio na fila", Wq, "u.t.")
    with col_c:
        secao("Taxa efetiva")
        card("λ̄ = λ(N − L)", lam_bar, "clientes/u.t.")
        secao("Relações de Little")
        card("L = λ̄ · W", lam_bar * W)
        card("Lq = λ̄ · Wq", lam_bar * Wq)

    st.divider()
    tabela_pn(Pn_list, max_n=N + 1)


# ══════════════════════════════════════════════
# MODELO M/G/1
# ══════════════════════════════════════════════
def pagina_mg1():
    st.header("Modelo M/G/1")
    st.caption("1 fila · 1 canal · chegadas Poisson · atendimento com distribuição genérica (média + variância) · fórmula de Pollaczek-Khintchine")

    col1, col2 = st.columns(2)
    with col1:
        lam    = st.number_input("Taxa de chegada λ", min_value=0.001, value=25.0, step=0.5, format="%.3f", key="mg1_lam")
        mu     = st.number_input("Taxa de atendimento μ (1/TMS)", min_value=0.001, value=40.0, step=0.5, format="%.3f", key="mg1_mu")
    with col2:
        sigma2 = st.number_input("Variância do tempo de serviço σ²", min_value=0.0, value=1/40**2,
                                  step=0.0001, format="%.6f", key="mg1_sigma2",
                                  help="σ²=0 → serviço determinístico; σ²=1/μ² → serviço exponencial (M/M/1)")
        st.markdown("""
        <small>
        💡 <b>Dicas de σ²:</b><br>
        • Exponencial (M/M/1): σ² = 1/μ²<br>
        • Determinístico (M/D/1): σ² = 0<br>
        • Erlang-k: σ² = 1/(k·μ²)
        </small>
        """, unsafe_allow_html=True)
    st.divider()

    rho = lam / mu
    if rho >= 1:
        erro("Condição de estabilidade violada: λ deve ser menor que μ (ρ < 1).")
        return

    # Fórmula de Pollaczek-Khintchine
    Lq = (lam**2 * sigma2 + rho**2) / (2 * (1 - rho))
    Wq = Lq / lam
    L  = rho + Lq
    W  = Wq + 1/mu
    P0 = 1 - rho

    # Comparativo M/M/1 para mesmos λ e μ
    Lq_mm1 = rho**2 / (1 - rho)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        secao("Utilização")
        card("ρ = λ/μ", rho)
        card("P0 = 1 − ρ", P0)
    with col_b:
        secao("Clientes no sistema / fila")
        card("L = ρ + Lq", L, "clientes")
        card("Lq (Pollaczek-Khintchine)", Lq, "clientes")
        secao("Tempos médios")
        card("W = Wq + 1/μ", W, "u.t.")
        card("Wq = Lq / λ", Wq, "u.t.")
    with col_c:
        secao("Comparativo com M/M/1")
        card("Lq equivalente M/M/1", Lq_mm1, "clientes")
        if Lq_mm1 > 1e-9:
            card("Razão Lq(atual) / Lq(M/M/1)", Lq / Lq_mm1)
        secao("Relações de Little")
        card("L = λ · W", lam * W)
        card("Lq = λ · Wq", lam * Wq)

    st.divider()
    st.info("**Fórmula de Pollaczek-Khintchine:** Lq = (λ²σ² + ρ²) / [2(1−ρ)] — "
            "válida para qualquer distribuição de serviço, bastando conhecer a média 1/μ e a variância σ².")


# ══════════════════════════════════════════════
# MODELO COM PRIORIDADES
# ══════════════════════════════════════════════
def _W_prioridade_sem(k, lambdas, mu, s):
    """W_k para disciplina SEM interrupção (s canais)."""
    lam_total   = sum(lambdas)
    r           = lam_total / mu
    sum_lam_k   = sum(lambdas[:k])        # Σ λi, i=1..k
    sum_lam_km1 = sum(lambdas[:k-1])      # Σ λi, i=1..k-1
    soma_j      = sum(r**j / math.factorial(j) for j in range(s))
    denom_inner = (math.factorial(s) * (s*mu - lam_total) / r**s * soma_j + s*mu) * \
                  (1 - sum_lam_km1/(s*mu)) * (1 - sum_lam_k/(s*mu))
    return 1/denom_inner + 1/mu

def _W_prioridade_com(k, lambdas, mu, s):
    """W_k para disciplina COM interrupção (s canais)."""
    sum_lam_k   = sum(lambdas[:k])
    sum_lam_km1 = sum(lambdas[:k-1])
    return (1/mu) / ((1 - sum_lam_km1/(s*mu)) * (1 - sum_lam_k/(s*mu)))

def pagina_prioridades():
    st.header("Modelo com Prioridades")
    st.caption("Múltiplas classes de prioridade · chegadas Poisson por classe · atendimento exponencial")

    # ── Entradas ──
    col1, col2 = st.columns(2)
    with col1:
        mu_p  = st.number_input("Taxa de atendimento μ (igual para todas as classes)", min_value=0.001, value=3.0, step=0.1, format="%.3f", key="prio_mu")
        s_p   = int(st.number_input("Número de canais s", min_value=1, value=1, step=1, key="prio_s"))
        tipo  = st.radio("Tipo de disciplina", ["Sem interrupção", "Com interrupção"], key="prio_tipo")
    with col2:
        K_cls = int(st.number_input("Número de classes de prioridade", min_value=2, max_value=6, value=3, step=1, key="prio_K"))
        st.markdown("<small>Classe 1 = maior prioridade</small>", unsafe_allow_html=True)

    lambdas_in = []
    cols_lam = st.columns(K_cls)
    for i in range(K_cls):
        default_vals = [0.2, 0.6, 1.2, 0.5, 0.5, 0.5]
        v = cols_lam[i].number_input(f"λ{i+1} (classe {i+1})", min_value=0.001,
                                      value=default_vals[i] if i < len(default_vals) else 0.5,
                                      step=0.1, format="%.3f", key=f"prio_lam{i}")
        lambdas_in.append(v)

    st.divider()

    lam_total = sum(lambdas_in)
    rho_total = lam_total / (s_p * mu_p)
    if rho_total >= 1:
        erro(f"Condição de estabilidade violada: ρ total = {rho_total:.4f} ≥ 1. Reduza λ ou aumente μ/s.")
        return

    # Verificação adicional para sem interrupção: todas as cargas parciais < 1
    for k in range(1, K_cls + 1):
        if sum(lambdas_in[:k]) >= s_p * mu_p:
            erro(f"Instabilidade parcial: Σλ₁..λ{k} = {sum(lambdas_in[:k]):.3f} ≥ s·μ = {s_p*mu_p:.3f}")
            return

    resultados = []
    for k in range(1, K_cls + 1):
        if tipo == "Sem interrupção":
            W_k  = _W_prioridade_sem(k, lambdas_in, mu_p, s_p)
        else:
            W_k  = _W_prioridade_com(k, lambdas_in, mu_p, s_p)
        Wq_k = W_k - 1/mu_p
        lam_k = lambdas_in[k-1]
        if tipo == "Com interrupção":
            lam_cum = sum(lambdas_in[:k])
            L_k  = lam_cum * W_k
            Lq_k = L_k - lam_cum/mu_p
        else:
            L_k  = lam_k * W_k
            Lq_k = L_k - lam_k/mu_p
        resultados.append({"k": k, "lam": lam_k, "W": W_k, "Wq": Wq_k, "L": L_k, "Lq": Lq_k})

    # ── Resumo geral ──
    secao(f"Parâmetros globais  (ρ total = {rho_total:.4f})")
    c1, c2, c3 = st.columns(3)
    c1.metric("λ total", f"{lam_total:.4f}")
    c2.metric("ρ total = λ/(s·μ)", f"{rho_total:.4f}")
    c3.metric("Canais s", s_p)

    st.divider()

    # ── Resultados por classe ──
    secao("Resultados por classe de prioridade")
    cols = st.columns(K_cls)
    for res in resultados:
        k = res["k"]
        with cols[k-1]:
            st.markdown(f"**🔹 Classe {k}** (λ{k} = {res['lam']:.3f})")
            st.metric("W — Tempo no sistema", f"{res['W']:.5f}")
            st.metric("Wq — Tempo na fila",   f"{res['Wq']:.5f}")
            st.metric("L — Nº médio sistema",  f"{res['L']:.5f}")
            st.metric("Lq — Nº médio fila",    f"{res['Lq']:.5f}")

    # ── Tabela comparativa ──
    st.divider()
    secao("Tabela comparativa")
    header = "| Classe | λk | W | Wq | L | Lq |\n|---|---|---|---|---|---|\n"
    rows = ""
    for res in resultados:
        rows += f"| {res['k']} | {res['lam']:.3f} | {res['W']:.5f} | {res['Wq']:.5f} | {res['L']:.5f} | {res['Lq']:.5f} |\n"
    st.markdown(header + rows)

    st.info(f"**Disciplina:** {tipo}. "
            "Classe 1 tem maior prioridade (menor tempo de espera). "
            "W e Wq crescem conforme a prioridade diminui.")


# ──────────────────────────────────────────────
# Sidebar + roteamento
# ──────────────────────────────────────────────
MODELOS = {
    "M/M/1":       pagina_mm1,
    "M/M/s > 1":   pagina_mms,
    "M/M/1/K":     pagina_mm1k,
    "M/M/s/K":     pagina_mmsk,
    "M/M/1/N":     pagina_mm1n,
    "M/M/s/N":     pagina_mmsn,
    "M/G/1":       pagina_mg1,
    "Prioridades": pagina_prioridades,
}

with st.sidebar:
    st.markdown("## 🔢 Teoria das Filas")
    st.markdown("**Otimização II — P108**")
    st.markdown("Prof. Dr. Paulo Roberto Maia")
    st.divider()
    st.markdown("### Selecione o modelo")
    modelo_selecionado = st.radio(
        label="Modelo",
        options=list(MODELOS.keys()),
        label_visibility="collapsed",
    )

MODELOS[modelo_selecionado]()