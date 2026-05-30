"""
=============================================================================
ESTUDO DE CASO: IA Probabilística para Previsão de Consumo de Energia
Módulo: app.py — Interface Streamlit
Estilo: Congresso Científico — Tema claro, tipografia acadêmica, PT-BR
=============================================================================
Execute com:  streamlit run app.py
=============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy import stats as scipy_stats
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_generator import generate_climate_energy_data
from energy_model import EnergyForecastModel, ModelMetrics

st.set_page_config(
    page_title="EnergyForecast — IA Probabilística",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# PALETA — TEMA CLARO ACADÊMICO
# =============================================================================
C_BG        = "#F5F7FA"   # fundo principal — cinza muito claro
C_SURFACE   = "#FFFFFF"   # superfície de cards e painéis
C_SIDEBAR   = "#EAECF2"   # fundo da sidebar
C_BORDER    = "#D0D7E3"   # bordas e divisores
C_ACCENT    = "#4F3BCC"   # violeta escuro — destaque primário
C_CYAN      = "#0077A8"   # azul petróleo — série temporal
C_TEXT      = "#1A2035"   # texto principal
C_MUTED     = "#5A6780"   # texto secundário / labels
C_ALERT     = "#C0392B"   # vermelho — eventos extremos
C_SUCCESS   = "#1A7A4A"   # verde escuro — status OK
C_WARN      = "#B06000"   # âmbar — atenção
C_GRID      = "#E2E7EF"   # grade dos gráficos
C_IC        = "rgba(79,59,204,0.08)"  # preenchimento IC

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=C_SURFACE,
    font=dict(family="IBM Plex Mono, monospace", color=C_MUTED, size=11),
    xaxis=dict(gridcolor=C_GRID, linecolor=C_BORDER, tickcolor=C_BORDER,
               title_font=dict(color=C_MUTED, size=11), tickfont=dict(size=10)),
    yaxis=dict(gridcolor=C_GRID, linecolor=C_BORDER, tickcolor=C_BORDER,
               title_font=dict(color=C_MUTED, size=11), tickfont=dict(size=10)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10, color=C_MUTED), borderwidth=0),
    margin=dict(l=4, r=4, t=32, b=4),
)

STYLE = f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600&family=IBM+Plex+Sans:wght@300;400;600;700&family=IBM+Plex+Serif:ital,wght@0,400;0,600;1,400&display=swap');

  html, body, [class*="css"] {{
      font-family: 'IBM Plex Sans', sans-serif;
      background-color: {C_BG};
      color: {C_TEXT};
  }}
  .stApp {{ background-color: {C_BG}; }}
  .block-container {{ padding: 2rem 2.5rem; max-width: 1440px; }}

  section[data-testid="stSidebar"] {{
      background-color: {C_SIDEBAR};
      border-right: 1px solid {C_BORDER};
  }}
  section[data-testid="stSidebar"] label,
  section[data-testid="stSidebar"] p {{
      color: {C_TEXT} !important;
  }}

  h1 {{
      font-family: 'IBM Plex Serif', serif;
      font-weight: 600;
      font-size: 1.40rem;
      color: {C_TEXT};
      border-bottom: 2px solid {C_ACCENT};
      padding-bottom: .55rem;
      margin-bottom: .3rem;
  }}
  h2 {{
      font-family: 'IBM Plex Serif', serif;
      font-weight: 400;
      font-style: italic;
      font-size: .95rem;
      color: {C_MUTED};
      margin-bottom: 1.2rem;
  }}

  .metric-card {{
      background-color: {C_SURFACE};
      border: 1px solid {C_BORDER};
      border-top: 3px solid {C_ACCENT};
      padding: 16px 14px 12px;
      margin: 0;
      box-shadow: 0 1px 3px rgba(0,0,0,.06);
  }}
  .metric-value {{
      font-family: 'IBM Plex Mono', monospace;
      font-size: 1.65rem;
      font-weight: 600;
      color: {C_TEXT};
      line-height: 1;
  }}
  .metric-label {{
      font-family: 'IBM Plex Sans', sans-serif;
      font-size: .70rem;
      font-weight: 600;
      color: {C_MUTED};
      text-transform: uppercase;
      letter-spacing: .09em;
      margin-top: 6px;
  }}
  .metric-sub {{
      font-family: 'IBM Plex Mono', monospace;
      font-size: .68rem;
      color: {C_ACCENT};
      margin-top: 3px;
  }}

  .status-card {{
      background-color: {C_SURFACE};
      border: 1px solid {C_BORDER};
      border-left: 4px solid {C_SUCCESS};
      padding: 20px 22px;
      box-shadow: 0 1px 3px rgba(0,0,0,.06);
  }}
  .status-score {{
      font-family: 'IBM Plex Mono', monospace;
      font-size: 2.8rem;
      font-weight: 600;
      line-height: 1;
  }}
  .status-label {{
      font-family: 'IBM Plex Sans', sans-serif;
      font-size: .68rem;
      text-transform: uppercase;
      letter-spacing: .12em;
      color: {C_MUTED};
      margin-top: 6px;
  }}
  .status-verdict {{
      font-family: 'IBM Plex Serif', serif;
      font-style: italic;
      font-size: .85rem;
      margin-top: 8px;
  }}

  .fig-label {{
      font-family: 'IBM Plex Mono', monospace;
      font-size: .63rem;
      text-transform: uppercase;
      letter-spacing: .14em;
      color: {C_ACCENT};
      margin-bottom: 3px;
      display: block;
  }}
  .fig-title {{
      font-family: 'IBM Plex Serif', serif;
      font-size: .90rem;
      color: {C_TEXT};
      font-weight: 600;
      margin-bottom: 2px;
      display: block;
  }}
  .fig-caption {{
      font-family: 'IBM Plex Sans', sans-serif;
      font-size: .72rem;
      color: {C_MUTED};
      font-style: italic;
      margin-bottom: 10px;
      line-height: 1.5;
      display: block;
  }}

  hr {{ border: none; border-top: 1px solid {C_BORDER}; margin: 1.6rem 0; }}

  .stTabs [data-baseweb="tab-list"] {{
      gap: 0;
      border-bottom: 1px solid {C_BORDER};
      background-color: transparent;
  }}
  .stTabs [data-baseweb="tab"] {{
      font-family: 'IBM Plex Mono', monospace;
      font-size: .70rem;
      letter-spacing: .08em;
      text-transform: uppercase;
      color: {C_MUTED};
      padding: 10px 20px;
      background: transparent;
      border: none;
  }}
  .stTabs [aria-selected="true"] {{
      color: {C_ACCENT};
      border-bottom: 2px solid {C_ACCENT};
      font-weight: 600;
  }}

  .stDataFrame {{ font-family: 'IBM Plex Mono', monospace; font-size: .80rem; }}
  button[kind] {{ border-radius: 0 !important; font-family: 'IBM Plex Mono', monospace; }}

  .stSlider label, .stSelectbox label, .stRadio label {{
      font-family: 'IBM Plex Mono', monospace;
      font-size: .75rem;
      color: {C_TEXT} !important;
  }}
  .stCaption {{ font-family: 'IBM Plex Mono', monospace; font-size: .70rem; color: {C_MUTED}; }}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


# =============================================================================
# HELPERS
# =============================================================================
def fig_header(label, titulo, legenda=""):
    st.markdown(
        f"<span class='fig-label'>{label}</span>"
        f"<span class='fig-title'>{titulo}</span>"
        + (f"<span class='fig-caption'>{legenda}</span>" if legenda else ""),
        unsafe_allow_html=True,
    )

def metric_card(col, valor, label, sub="", cor_top=None):
    cor = cor_top or C_ACCENT
    with col:
        st.markdown(
            f"<div class='metric-card' style='border-top-color:{cor}'>"
            f"<div class='metric-value'>{valor}</div>"
            f"<div class='metric-label'>{label}</div>"
            + (f"<div class='metric-sub'>{sub}</div>" if sub else "")
            + "</div>",
            unsafe_allow_html=True,
        )

def aplicar_layout(fig, height=360, extra=None):
    layout = dict(**PLOT_LAYOUT, height=height)
    if extra:
        layout.update(extra)
    fig.update_layout(**layout)
    return fig


# =============================================================================
# CACHE
# =============================================================================
@st.cache_resource(show_spinner=False)
def treinar_modelo():
    df     = generate_climate_energy_data(n_hours=2160, seed=42)
    modelo = EnergyForecastModel()
    metr   = modelo.fit(df)
    return df, modelo, metr

@st.cache_data(show_spinner=False)
def gerar_previsoes(_modelo, _df):
    return _modelo.predict(_df)


# =============================================================================
# SIDEBAR
# =============================================================================
def render_sidebar():
    with st.sidebar:
        st.markdown(
            f"<div style='font-family:IBM Plex Mono,monospace;font-size:.63rem;"
            f"text-transform:uppercase;letter-spacing:.14em;color:{C_ACCENT};"
            f"margin-bottom:3px'>Estudo de Caso</div>"
            f"<div style='font-family:IBM Plex Serif,serif;font-size:1.05rem;"
            f"color:{C_TEXT};font-weight:600;margin-bottom:2px'>IA Probabilística</div>"
            f"<div style='font-family:IBM Plex Sans,sans-serif;font-size:.75rem;"
            f"color:{C_MUTED};margin-bottom:18px'>Previsão de Consumo de Energia<br>"
            f"Regressão Bayesiana — 90 dias</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        pagina = st.radio(
            "Seção",
            ["I.  Dashboard", "II. Qualidade do Modelo", "III. Documentação"],
            label_visibility="collapsed",
        )
        st.divider()

        st.markdown(
            f"<div style='font-family:IBM Plex Mono,monospace;font-size:.63rem;"
            f"text-transform:uppercase;letter-spacing:.12em;color:{C_MUTED};"
            f"margin-bottom:8px'>Controles de Visualização</div>",
            unsafe_allow_html=True,
        )
        n_horas = st.slider("Horizonte (horas)", 24, 336, 168, step=24)
        nivel_ic = st.selectbox("Intervalo de confiança", ["80%", "90%", "95%"], index=2)

        st.divider()
        st.markdown(
            f"<div style='font-family:IBM Plex Mono,monospace;font-size:.63rem;"
            f"text-transform:uppercase;letter-spacing:.12em;color:{C_MUTED};"
            f"margin-bottom:8px'>Simulação de Cenário</div>",
            unsafe_allow_html=True,
        )
        evento = st.selectbox("Evento climático", ["Nenhum", "Onda de Calor", "Onda de Frio"])

        st.divider()
        st.markdown(
            f"<div style='font-family:IBM Plex Mono,monospace;font-size:.62rem;"
            f"color:{C_MUTED};line-height:1.9'>"
            f"Modelo: Bayesian Ridge<br>"
            f"Dados: Sintéticos, horário<br>"
            f"Periodo: 90 dias · 2.160 obs.<br>"
            f"Semente: 42 (reproduzivel)</div>",
            unsafe_allow_html=True,
        )
    return pagina, n_horas, nivel_ic, evento


# =============================================================================
# PAGINA I — DASHBOARD
# =============================================================================
def pagina_dashboard(df, modelo, metrics, resultado, n_horas, nivel_ic, evento):
    st.markdown(
        "<h1>I. Dashboard — Previsão de Consumo de Energia</h1>"
        "<h2>Previsoes probabilísticas com intervalos de confiança calibrados "
        "sob cenários de eventos climáticos extremos</h2>",
        unsafe_allow_html=True,
    )

    consumo_atual = df["consumo_kwh"].iloc[-1]
    consumo_prev  = resultado.y_pred_mean[-1]
    consumo_24h   = df["consumo_kwh"].tail(24).mean()
    temp_atual    = df["temperatura"].iloc[-1]
    n_eventos     = int(df["onda_calor"].sum() + df["onda_frio"].sum())
    erro_abs      = abs(consumo_prev - consumo_atual)

    c1, c2, c3, c4, c5 = st.columns(5)
    metric_card(c1, f"{consumo_atual:.1f}", "Consumo Observado (kWh)", "Ultima observacao")
    metric_card(c2, f"{consumo_prev:.1f}", "Previsao IA (kWh)",
                f"Erro: {erro_abs:.1f} kWh",
                cor_top=C_CYAN if erro_abs < 10 else C_WARN)
    metric_card(c3, f"{consumo_24h:.1f}", "Media 24 h (kWh)", "Media movel")
    metric_card(c4, f"{temp_atual:.1f} C", "Temperatura do Ar", "Instante atual")
    metric_card(c5, f"{n_eventos} h", "Eventos Extremos",
                "Horas com onda calor/frio",
                cor_top=C_ALERT if n_eventos > 0 else C_BORDER)

    st.markdown("<div style='margin-top:22px'></div>", unsafe_allow_html=True)

    # Figura 1
    fig_header(
        "Figura 1.",
        "Consumo de Energia — Observado vs. Previsão Bayesiana",
        f"Região sombreada: intervalo de credibilidade {nivel_ic}. "
        "Marcadores vermelhos indicam eventos climáticos extremos.",
    )
    idx   = len(df) - n_horas
    dfv   = df.tail(n_horas).copy()
    ymean = resultado.y_pred_mean[idx:]
    lb, ub = resultado.intervals[nivel_ic]
    lbv, ubv = lb[idx:], ub[idx:]

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=pd.concat([dfv["datetime"], dfv["datetime"].iloc[::-1]]),
        y=np.concatenate([ubv, lbv[::-1]]),
        fill="toself", fillcolor=C_IC,
        line=dict(color="rgba(0,0,0,0)"),
        name=f"IC {nivel_ic}", hoverinfo="skip",
    ))
    fig1.add_trace(go.Scatter(
        x=dfv["datetime"], y=dfv["consumo_kwh"],
        mode="lines", line=dict(color=C_MUTED, width=1.2, dash="dot"),
        name="Observado",
        hovertemplate="Observado: %{y:.1f} kWh<br>%{x}<extra></extra>",
    ))
    fig1.add_trace(go.Scatter(
        x=dfv["datetime"], y=ymean,
        mode="lines", line=dict(color=C_CYAN, width=2.2),
        name="Previsao",
        hovertemplate="Previsão: %{y:.1f} kWh<br>%{x}<extra></extra>",
    ))
    mk = (dfv["onda_calor"] == 1) | (dfv["onda_frio"] == 1)
    if mk.any():
        fig1.add_trace(go.Scatter(
            x=dfv["datetime"][mk], y=dfv["consumo_kwh"][mk],
            mode="markers", marker=dict(color=C_ALERT, size=5),
            name="Evento extremo",
        ))
    aplicar_layout(fig1, height=370, extra=dict(
        xaxis_title="Data / Hora",
        yaxis_title="Consumo de Energia (kWh)",
        legend=dict(orientation="h", y=1.06, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=10)),
    ))
    st.plotly_chart(fig1, use_container_width=True)

    ca, cb, cc = st.columns(3)

    with ca:
        fig_header("Figura 2.", "Consumo Médio por Hora do Dia",
                   "Perfil de carga temporal médio sobre o período de 90 dias.")
        ph = df.groupby("hora")["consumo_kwh"].mean().reset_index()
        f2 = go.Figure(go.Bar(
            x=ph["hora"], y=ph["consumo_kwh"],
            marker=dict(
                color=ph["consumo_kwh"],
                colorscale=[[0, C_GRID], [0.5, C_ACCENT], [1, C_CYAN]],
                line=dict(width=0),
            ),
        ))
        aplicar_layout(f2, height=280, extra=dict(
            xaxis_title="Hora do Dia", yaxis_title="kWh (medio)", bargap=0.05,
        ))
        st.plotly_chart(f2, use_container_width=True)

    with cb:
        fig_header("Figura 3.", "Temperatura vs. Consumo",
                   "Subconjunto de 500 amostras. Cor: flag de onda de calor.")
        am = df.sample(500, random_state=42)
        f3 = go.Figure(go.Scatter(
            x=am["temperatura"], y=am["consumo_kwh"],
            mode="markers",
            marker=dict(
                color=am["onda_calor"],
                colorscale=[[0, C_ACCENT], [1, C_ALERT]],
                size=5, opacity=.55, line=dict(width=0),
            ),
            hovertemplate="T: %{x:.1f}°C<br>C: %{y:.1f} kWh<extra></extra>",
        ))
        aplicar_layout(f3, height=280, extra=dict(
            xaxis_title="Temperatura (°C)",
            yaxis_title="Consumo (kWh)",
        ))
        st.plotly_chart(f3, use_container_width=True)

    with cc:
        fig_header("Figura 4.", "Distribuição: Observado vs. Previsto",
                   "Sobreposição dos histogramas de consumo real e previsto.")
        f4 = go.Figure()
        f4.add_trace(go.Histogram(
            x=df["consumo_kwh"], nbinsx=40, name="Observado",
            marker_color=C_MUTED, opacity=.55,
            histnorm="probability density", marker_line=dict(width=0),
        ))
        f4.add_trace(go.Histogram(
            x=resultado.y_pred_mean, nbinsx=40, name="Previsto",
            marker_color=C_CYAN, opacity=.70,
            histnorm="probability density", marker_line=dict(width=0),
        ))
        aplicar_layout(f4, height=280, extra=dict(
            barmode="overlay",
            xaxis_title="kWh", yaxis_title="Densidade",
            legend=dict(orientation="h", y=1.06, font=dict(size=10)),
        ))
        st.plotly_chart(f4, use_container_width=True)


# =============================================================================
# PAGINA II — QUALIDADE DO MODELO
# =============================================================================
def pagina_qualidade(df, modelo, metrics, resultado):
    st.markdown(
        "<h1>II. Qualidade do Modelo — Calibração e Anti-Alucinação</h1>"
        "<h2>Evidências estatísticas de que o modelo produz previsões probabilísticas "
        "confiáveis, sem excesso de confiança (alucinação)</h2>",
        unsafe_allow_html=True,
    )

    score     = metrics.hallucination_index
    cor_s     = C_SUCCESS if score >= 0.85 else C_WARN if score >= 0.70 else C_ALERT
    veredicto = ("Modelo bem calibrado" if score >= 0.85
                 else "Requer monitoramento" if score >= 0.70
                 else "Nao confiavel — recalibrar")

    col_s, col_exp = st.columns([1, 2])
    with col_s:
        st.markdown(
            f"<div class='status-card' style='border-left-color:{cor_s}'>"
            f"<div class='status-label'>Indice Anti-Alucinacao</div>"
            f"<div class='status-score' style='color:{cor_s}'>{score:.0%}</div>"
            f"<div class='status-verdict' style='color:{cor_s}'>{veredicto}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with col_exp:
        st.markdown(
            f"<div style='font-family:IBM Plex Serif,serif;font-size:.88rem;"
            f"color:{C_TEXT};line-height:1.8;padding-left:16px'>"
            f"<b>Definição.</b> Em previsão probabilística, <i>alucinação</i> ocorre "
            f"quando os intervalos de credibilidade declarados não atingem sua cobertura "
            f"nominal empiricamente — um modelo que afirma IC 95% mas cobre apenas 60% "
            f"dos valores observados é estatisticamente sobreconfiante.<br><br>"
            f"<b>Índice composto</b> (0–1): erro de calibração (40%) · R² (40%) · "
            f"RMSE normalizado (20%). Score ≥ 0,85 indica aptidão para produção.<br><br>"
            f"<b>Tolerância:</b> ±5 pontos percentuais por nível de confiança. "
            f"Violações geram falha automática no <code>test_model.py</code>.</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, f"{metrics.mae:.3f}", "MAE (kWh)", "Erro Absoluto Medio",
                cor_top=C_SUCCESS if metrics.mae < 15 else C_WARN)
    metric_card(c2, f"{metrics.rmse:.3f}", "RMSE (kWh)", "Raiz do Erro Quadratico",
                cor_top=C_SUCCESS if metrics.rmse < 20 else C_WARN)
    metric_card(c3, f"{metrics.r2:.4f}", "R²", "Coeficiente de determinação",
                cor_top=C_SUCCESS if metrics.r2 > 0.75 else C_WARN)
    metric_card(c4, f"{metrics.sharpness:.1f}", "Sharpness (kWh)", "Largura media IC 95%",
                cor_top=C_SUCCESS if metrics.sharpness < 60 else C_WARN)

    st.markdown("<div style='margin-top:22px'></div>", unsafe_allow_html=True)

    col_cal, col_res = st.columns(2)

    with col_cal:
        fig_header(
            "Figura 5.", "Diagrama de Confiabilidade (Reliability Diagram)",
            "Cobertura nominal vs. empírica. Faixa verde: tolerância ±5 pp. "
            "Pontos dentro da faixa confirmam ausência de alucinação.",
        )
        noms  = [0.80, 0.90, 0.95]
        covs  = [metrics.coverage_80, metrics.coverage_90, metrics.coverage_95]
        cpts  = [C_SUCCESS if abs(r - n) < .05 else C_ALERT for n, r in zip(noms, covs)]
        xtol  = np.linspace(0.70, 1.0, 100)

        f5 = go.Figure()
        f5.add_trace(go.Scatter(
            x=np.concatenate([xtol, xtol[::-1]]),
            y=np.concatenate([xtol + .05, (xtol - .05)[::-1]]),
            fill="toself", fillcolor=f"rgba(26,122,74,.10)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Tolerância ±5 pp", hoverinfo="skip",
        ))
        f5.add_trace(go.Scatter(
            x=[.70, 1.0], y=[.70, 1.0], mode="lines",
            line=dict(color=C_BORDER, width=1, dash="dot"),
            name="Calibração perfeita",
        ))
        f5.add_trace(go.Scatter(
            x=noms, y=covs, mode="markers+lines",
            marker=dict(size=14, color=cpts, symbol="square",
                        line=dict(color=C_TEXT, width=1)),
            line=dict(color=C_ACCENT, width=1.5),
            name="Modelo",
            text=[f"Nominal:{n:.0%} | Empírico:{r:.1%}" for n, r in zip(noms, covs)],
            hoverinfo="text",
        ))
        aplicar_layout(f5, height=300, extra=dict(
            xaxis=dict(title="Cobertura Nominal", range=[.70, 1.0], tickformat=".0%",
                       gridcolor=C_GRID, linecolor=C_BORDER, tickfont=dict(size=10),
                       title_font=dict(size=11)),
            yaxis=dict(title="Cobertura Empírica", range=[.70, 1.0], tickformat=".0%",
                       gridcolor=C_GRID, linecolor=C_BORDER, tickfont=dict(size=10),
                       title_font=dict(size=11)),
            legend=dict(orientation="h", y=-0.30, font=dict(size=10)),
        ))
        st.plotly_chart(f5, use_container_width=True)

        st.dataframe(pd.DataFrame({
            "Nominal":   ["80%", "90%", "95%"],
            "Empírico":  [f"{metrics.coverage_80:.1%}", f"{metrics.coverage_90:.1%}",
                          f"{metrics.coverage_95:.1%}"],
            "Desvio":    [f"{abs(metrics.coverage_80-.80)*100:+.1f} pp",
                          f"{abs(metrics.coverage_90-.90)*100:+.1f} pp",
                          f"{abs(metrics.coverage_95-.95)*100:+.1f} pp"],
            "Resultado": ["Aprovado" if abs(metrics.coverage_80-.80)<.05 else "Reprovado",
                          "Aprovado" if abs(metrics.coverage_90-.90)<.05 else "Reprovado",
                          "Aprovado" if abs(metrics.coverage_95-.95)<.05 else "Reprovado"],
        }), hide_index=True, use_container_width=True)

    with col_res:
        fig_header(
            "Figura 6.", "Distribuição dos Resíduos",
            "Histograma dos erros de previsão com densidade normal ajustada. "
            "Baixo viés e simetria indicam ausência de erro sistemático.",
        )
        res      = df["consumo_kwh"].values - resultado.y_pred_mean
        mu, sigma = scipy_stats.norm.fit(res)
        xr       = np.linspace(res.min(), res.max(), 300)

        f6 = go.Figure()
        f6.add_trace(go.Histogram(
            x=res, nbinsx=50, name="Resíduos",
            marker_color=C_ACCENT, opacity=.60,
            histnorm="probability density", marker_line=dict(width=0),
        ))
        f6.add_trace(go.Scatter(
            x=xr, y=scipy_stats.norm.pdf(xr, mu, sigma),
            mode="lines", line=dict(color=C_SUCCESS, width=2.2),
            name=f"N({mu:.2f}, {sigma:.2f})",
        ))
        f6.add_vline(x=0, line_color=C_MUTED, line_dash="dash", line_width=1)
        aplicar_layout(f6, height=300, extra=dict(
            xaxis_title="Resíduo: observado - previsto (kWh)",
            yaxis_title="Densidade de probabilidade",
            legend=dict(orientation="h", y=-0.30, font=dict(size=10)),
        ))
        st.plotly_chart(f6, use_container_width=True)

        st.dataframe(pd.DataFrame({
            "Estatística": ["Viés (média)", "Desvio Padrão", "Assimetria", "Curtose excessiva"],
            "Valor": [f"{res.mean():.4f} kWh", f"{res.std():.4f} kWh",
                      f"{scipy_stats.skew(res):.4f}", f"{scipy_stats.kurtosis(res):.4f}"],
            "Avaliação": [
                "Sem viés" if abs(res.mean()) < 1 else "Viés detectado",
                "Dispersão do erro",
                "Quase simétrico" if abs(scipy_stats.skew(res)) < .5 else "Assimétrico",
                "Quase normal" if abs(scipy_stats.kurtosis(res)) < 1.5 else "Caudas pesadas",
            ],
        }), hide_index=True, use_container_width=True)

    st.divider()

    col_fi, col_unc = st.columns(2)

    with col_fi:
        fig_header(
            "Figura 7.", "Coeficientes das Variáveis (Bayesian Ridge)",
            "Valor absoluto dos coeficientes posteriores médios, ordenados por magnitude.",
        )
        fi = modelo.get_feature_importance().sort_values("importancia")
        f7 = go.Figure(go.Bar(
            x=fi["importancia"], y=fi["feature"], orientation="h",
            marker=dict(
                color=fi["importancia"],
                colorscale=[[0, C_GRID], [0.6, C_ACCENT], [1, C_CYAN]],
                line=dict(width=0),
            ),
            text=fi["coeficiente"].apply(lambda x: f"{x:+.3f}"),
            textposition="outside",
            textfont=dict(family="IBM Plex Mono", size=9, color=C_MUTED),
        ))
        aplicar_layout(f7, height=380, extra=dict(
            xaxis_title="|Coeficiente|",
            yaxis=dict(gridcolor=C_GRID, linecolor=C_BORDER,
                       tickfont=dict(family="IBM Plex Mono", size=10)),
            margin=dict(l=4, r=80, t=32, b=4),
        ))
        st.plotly_chart(f7, use_container_width=True)

    with col_unc:
        fig_header(
            "Figura 8.", "Incerteza Preditiva por Condição Climática",
            "Desvio padrão posterior em condições normais vs. eventos extremos. "
            "Maior incerteza em eventos sinaliza honestidade epistêmica do modelo.",
        )
        ys  = resultado.y_pred_std
        mx  = (df["onda_calor"] == 1) | (df["onda_frio"] == 1)

        f8 = go.Figure()
        f8.add_trace(go.Histogram(
            x=ys[~mx], nbinsx=35, name="Condição normal",
            marker_color=C_CYAN, opacity=.60,
            histnorm="probability density", marker_line=dict(width=0),
        ))
        f8.add_trace(go.Histogram(
            x=ys[mx], nbinsx=35, name="Evento extremo",
            marker_color=C_ALERT, opacity=.60,
            histnorm="probability density", marker_line=dict(width=0),
        ))
        for v, c, lbl in [
            (ys[~mx].mean(), C_CYAN,  f"mi={ys[~mx].mean():.2f}"),
            (ys[mx].mean(),  C_ALERT, f"mi={ys[mx].mean():.2f}"),
        ]:
            f8.add_vline(x=v, line_color=c, line_dash="dash", line_width=1.2,
                         annotation_text=lbl,
                         annotation_font=dict(family="IBM Plex Mono", size=9, color=c))
        aplicar_layout(f8, height=380, extra=dict(
            barmode="overlay",
            xaxis_title="Desvio Padrão Preditivo (kWh)",
            yaxis_title="Densidade de probabilidade",
            legend=dict(orientation="h", y=-0.18, font=dict(size=10)),
        ))
        st.plotly_chart(f8, use_container_width=True)


# =============================================================================
# PAGINA III — DOCUMENTACAO
# =============================================================================
def pagina_sobre(metrics):
    st.markdown(
        "<h1>III. Documentação — Estudo de Caso Científico</h1>"
        "<h2>Arquitetura, metodologia de validação e direções de pesquisa "
        "para o artigo científico</h2>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"<div style='font-family:IBM Plex Serif,serif;color:{C_TEXT};"
            f"font-size:.90rem;line-height:1.85'>"
            f"<b>1. Arquitetura do Modelo</b><br>"
            f"<span style='color:{C_MUTED}'>Tipo: Regressão Ridge Bayesiana<br>"
            f"Biblioteca: scikit-learn 1.3+<br>"
            f"Max. iterações: 500 · Tolerância: 1×10⁻⁴</span><br><br>"
            f"<b>2. Motivação Probabilística</b><br>"
            f"<span style='color:{C_MUTED}'>"
            f"Ao contrário de modelos de estimativa pontual, esta abordagem retorna "
            f"uma distribuição preditiva posterior completa por observação, permitindo "
            f"quantificação da incerteza aleatória e epistêmica. O modelo declara "
            f"<i>o que não sabe</i>, em vez de produzir saídas com excesso de confiança."
            f"</span><br><br>"
            f"<b>3. Variáveis de Entrada (13 features)</b>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame({
            "Variável": ["temperatura", "umidade", "radiacao_solar", "vento",
                         "onda_calor", "onda_frio", "hora_sin / hora_cos",
                         "mes_sin / mes_cos", "fim_semana",
                         "temp_x_hora_sin", "temperatura_sq"],
            "Descrição": [
                "Temperatura do ar (°C)", "Umidade relativa (%)",
                "Irradiância solar (W/m²)", "Velocidade do vento (m/s)",
                "Flag onda de calor (0/1)", "Flag onda de frio (0/1)",
                "Codificação cíclica da hora", "Codificação cíclica do mês",
                "Flag fim de semana (0/1)",
                "Interação temperatura × hora", "Temperatura ao quadrado",
            ],
        }), hide_index=True, use_container_width=True)

    with col2:
        st.markdown(
            f"<div style='font-family:IBM Plex Serif,serif;color:{C_TEXT};"
            f"font-size:.90rem;line-height:1.85'>"
            f"<b>4. Mecanismo Anti-Alucinação</b><br>"
            f"<span style='color:{C_MUTED}'>"
            f"Alucinação em IA probabilística: intervalos de credibilidade declarados "
            f"não atingem sua cobertura nominal empiricamente. Tolerância: "
            f"≤5 pontos percentuais por nível. Validação automatizada via 30 testes "
            f"unitários (5 suites) — falha de calibração bloqueia o deploy.</span>"
            f"<br><br><b>5. Métricas de Qualidade</b>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame({
            "Métrica": ["MAE", "RMSE", "R²", "Cobertura IC 80%", "Cobertura IC 90%",
                        "Cobertura IC 95%", "Erro de Calibração", "Índice Anti-Alucinação"],
            "Valor": [f"{metrics.mae:.3f} kWh", f"{metrics.rmse:.3f} kWh",
                      f"{metrics.r2:.4f}", f"{metrics.coverage_80:.1%}",
                      f"{metrics.coverage_90:.1%}", f"{metrics.coverage_95:.1%}",
                      f"{metrics.calibration_error:.4f}", f"{metrics.hallucination_index:.4f}"],
            "Limiar": ["< 15 kWh", "< 20 kWh", "> 0,75", "75–85%",
                       "85–95%", "90–100%", "< 0,05", "> 0,80"],
            "Resultado": [
                "Aprovado" if metrics.mae < 15 else "Reprovado",
                "Aprovado" if metrics.rmse < 20 else "Reprovado",
                "Aprovado" if metrics.r2 > .75 else "Reprovado",
                "Aprovado" if abs(metrics.coverage_80-.80) < .05 else "Reprovado",
                "Aprovado" if abs(metrics.coverage_90-.90) < .05 else "Reprovado",
                "Aprovado" if abs(metrics.coverage_95-.95) < .05 else "Reprovado",
                "Aprovado" if metrics.calibration_error < .05 else "Reprovado",
                "Aprovado" if metrics.hallucination_index >= .80 else "Reprovado",
            ],
        }), hide_index=True, use_container_width=True)

    st.divider()
    st.markdown(
        f"<div style='font-family:IBM Plex Serif,serif;font-size:.90rem;"
        f"color:{C_TEXT};margin-bottom:14px'><b>6. Direções de Pesquisa Futura</b></div>",
        unsafe_allow_html=True,
    )
    st.dataframe(pd.DataFrame({
        "Linha de Pesquisa": [
            "Predição Conformal",
            "Integração Cidade Inteligente",
            "Conformidade com LGPD",
            "Deploy em Edge Computing",
            "Gêmeo Digital (Digital Twin)",
            "IA Explicável (XAI)",
        ],
        "Proposta": [
            "Garantias de cobertura livres de distribuição via inferência conformal particionada",
            "Integração de sensores IoT em tempo real para redes municipais (Garuva/SC)",
            "Framework de rastreabilidade de decisões alinhado ao Art. 20 da LGPD brasileira",
            "Modelo bayesiano leve em medidores inteligentes embarcados (NFV/SDN)",
            "Gêmeo digital da rede elétrica municipal com cenários de eventos climáticos extremos",
            "Decomposição de contribuição por variável climática por hora via SHAP",
        ],
        "Relevância": [
            "Inovação acadêmica", "Aplicação direta",
            "Pesquisa aplicada", "Segurança de redes / NFV",
            "Impacto social", "Conformidade regulatória",
        ],
    }), hide_index=True, use_container_width=True)


# =============================================================================
# MAIN
# =============================================================================
def main():
    with st.spinner("Inicializando modelo probabilístico..."):
        df, modelo, metrics = treinar_modelo()
        resultado = gerar_previsoes(modelo, df)

    pagina, n_horas, nivel_ic, evento = render_sidebar()

    if pagina == "I.  Dashboard":
        pagina_dashboard(df, modelo, metrics, resultado, n_horas, nivel_ic, evento)
    elif pagina == "II. Qualidade do Modelo":
        pagina_qualidade(df, modelo, metrics, resultado)
    else:
        pagina_sobre(metrics)


if __name__ == "__main__":
    main()
