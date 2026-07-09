"""
DoE LabBook — Ferramenta de Design of Experiments + Otimização Bayesiana
========================================================================
Aplicativo Streamlit para planejamento e análise de experimentos (DoE)
e otimização bayesiana sequencial, voltado ao ensino de química de
processos / síntese orgânica.

ABA 1 — DoE clássico:
  - Planejamento Fatorial Completo (2k) e CCD face-centered
  - Análise de regressão com ANOVA completa (statsmodels)
  - Teste de falta de ajuste (lack-of-fit)
  - Superfície de resposta 3D e contour (plotly)
  - Interpretação automática via API Claude
  - Exportação para Word (.docx) e Excel (.xlsx)

ABA 2 — Otimização Bayesiana:
  - Processo Gaussiano (scikit-learn, kernel Matérn 2.5) + Expected Improvement
  - Dados iniciais: importados do DoE OU inseridos da literatura (template)
  - Loop sequencial: sugere próximo ponto -> usuário roda -> insere -> repete
  - Persistência via JSON (exportar/importar estado)
  - Gráfico de convergência + interpretação Claude
  - Função de teste com ótimo conhecido (validação)

Autor: LABSO / UFRJ
"""

import io
import json
import itertools
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.api as sm
import plotly.graph_objects as go
from scipy import stats
from scipy.stats import norm

# Processo Gaussiano para a otimização bayesiana
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

# Bibliotecas de exportação
from docx import Document
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURAÇÃO DA PÁGINA
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="DoE LabBook", page_icon="🧪", layout="wide")

GOAL_COLOR = {"Maximizar": "#059669", "Minimizar": "#ef4444", "Alvo": "#f59e0b"}

# ─────────────────────────────────────────────────────────────────────────────
# INICIALIZAÇÃO DO ESTADO
# ─────────────────────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "design_type": "Fatorial Completo (2k)",
        "n_factors": 2,
        "n_responses": 1,
        "center_points": 3,
        "factors": [
            {"nome": "Fator 1", "unidade": "", "baixo": 0.0, "alto": 0.0},
            {"nome": "Fator 2", "unidade": "", "baixo": 0.0, "alto": 0.0},
        ],
        "responses": [{"nome": "Resposta 1", "unidade": "", "objetivo": "Maximizar"}],
        "matrix": None,
        "results": None,
        "meta": {"reacao": "", "operador": "", "instituicao": ""},
        # Estado da otimização bayesiana
        "bo": None,   # dict quando ativo; None antes da escolha da fonte
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─────────────────────────────────────────────────────────────────────────────
# ══════════════════ SEÇÃO 1 — FUNÇÕES DO DoE CLÁSSICO ══════════════════════
# ─────────────────────────────────────────────────────────────────────────────

def gerar_matriz(design_type, factors, responses, center_points):
    """Gera a matriz de planejamento em variáveis codificadas e reais."""
    nf = len(factors)
    linhas_cod = []
    for combo in itertools.product([-1, 1], repeat=nf):
        linhas_cod.append(("Fatorial", list(combo)))
    if design_type.startswith("CCD"):
        for j in range(nf):
            axial_p = [0]*nf; axial_p[j] = 1
            linhas_cod.append(("Axial", axial_p))
            axial_m = [0]*nf; axial_m[j] = -1
            linhas_cod.append(("Axial", axial_m))
    for _ in range(center_points):
        linhas_cod.append(("Central", [0]*nf))

    dados = []
    for i, (tipo, cod) in enumerate(linhas_cod, start=1):
        linha = {"Run": i, "Tipo": tipo}
        for j, f in enumerate(factors):
            linha[f"{f['nome']} (cod)"] = cod[j]
        for j, f in enumerate(factors):
            centro = (f["alto"] + f["baixo"]) / 2
            meia = (f["alto"] - f["baixo"]) / 2
            linha[f"{f['nome']}"] = round(centro + cod[j]*meia, 4)
        for r in responses:
            linha[r["nome"]] = np.nan
        dados.append(linha)
    return pd.DataFrame(dados)


def construir_termos(X_cod, nf, design_type):
    """Constrói matriz de termos: intercepto, principais, interações, quadráticos."""
    n = X_cod.shape[0]
    cols = [np.ones(n)]; labels = ["Intercepto"]
    for j in range(nf):
        cols.append(X_cod[:, j]); labels.append(f"x{j+1}")
    for i in range(nf):
        for j in range(i+1, nf):
            cols.append(X_cod[:, i]*X_cod[:, j]); labels.append(f"x{i+1}·x{j+1}")
    if design_type.startswith("CCD"):
        for j in range(nf):
            cols.append(X_cod[:, j]**2); labels.append(f"x{j+1}²")
    return np.column_stack(cols), labels


def analisar_resposta(matrix, factors, resp, design_type):
    """Ajusta o modelo de regressão para uma resposta e calcula estatísticas."""
    nf = len(factors); nome_resp = resp["nome"]
    df = matrix.dropna(subset=[nome_resp]).copy()
    y = df[nome_resp].values.astype(float)
    cod_cols = [f"{f['nome']} (cod)" for f in factors]
    X_cod = df[cod_cols].values.astype(float)
    Xt, labels = construir_termos(X_cod, nf, design_type)
    n, p = Xt.shape
    if n < p + 1:
        return {"erro": f"Dados insuficientes: {n} corridas para {p} termos."}
    modelo = sm.OLS(y, Xt).fit()

    grid = np.linspace(-1, 1, 25)
    XX, YY = np.meshgrid(grid, grid)
    Z = np.zeros_like(XX)
    for a in range(XX.shape[0]):
        for b in range(XX.shape[1]):
            cod = np.zeros(nf); cod[0] = XX[a, b]
            if nf > 1: cod[1] = YY[a, b]
            termos, _ = construir_termos(cod.reshape(1, -1), nf, design_type)
            Z[a, b] = float(modelo.predict(termos)[0])

    def cod_para_real(v, f):
        return (f["alto"]+f["baixo"])/2 + v*(f["alto"]-f["baixo"])/2
    X_real = cod_para_real(XX, factors[0])
    Y_real = cod_para_real(YY, factors[1]) if nf > 1 else YY

    if resp["objetivo"] == "Minimizar":
        idx = np.unravel_index(np.argmin(Z), Z.shape)
    else:
        idx = np.unravel_index(np.argmax(Z), Z.shape)
    otimo = {"f1": float(X_real[idx]),
             "f2": float(Y_real[idx]) if nf > 1 else None,
             "valor": float(Z[idx])}

    lof = calcular_lack_of_fit(df, factors, y, modelo, Xt)
    return {"nome": nome_resp, "unidade": resp["unidade"], "objetivo": resp["objetivo"],
            "labels": labels, "coef": modelo.params, "se": modelo.bse,
            "tvalues": modelo.tvalues, "pvalues": modelo.pvalues,
            "r2": modelo.rsquared, "r2_adj": modelo.rsquared_adj,
            "fvalue": modelo.fvalue, "f_pvalue": modelo.f_pvalue,
            "n": n, "p": p, "fitted": modelo.fittedvalues, "observed": y,
            "surface": {"X": X_real, "Y": Y_real, "Z": Z},
            "otimo": otimo, "lack_of_fit": lof, "factors": factors}


def calcular_lack_of_fit(df, factors, y, modelo, Xt):
    """Teste de falta de ajuste via pontos centrais replicados."""
    centrais = df[df["Tipo"] == "Central"]
    if len(centrais) < 2:
        return None
    resp_cols = [c for c in df.columns
                 if c not in ["Run", "Tipo"]
                 and c not in [f"{f['nome']}" for f in factors]
                 and c not in [f"{f['nome']} (cod)" for f in factors]]
    y_central = centrais[resp_cols[0]].values.astype(float)
    ss_pure = np.sum((y_central - y_central.mean())**2)
    df_pure = len(y_central) - 1
    resid = y - modelo.fittedvalues
    ss_resid = np.sum(resid**2)
    df_resid = len(y) - Xt.shape[1]
    ss_lof = ss_resid - ss_pure
    df_lof = df_resid - df_pure
    if df_lof <= 0 or df_pure <= 0 or ss_pure <= 0:
        return None
    ms_lof = ss_lof/df_lof; ms_pure = ss_pure/df_pure
    f_lof = ms_lof/ms_pure
    p_lof = 1 - stats.f.cdf(f_lof, df_lof, df_pure)
    return {"ss_lof": ss_lof, "df_lof": df_lof, "ms_lof": ms_lof,
            "ss_pure": ss_pure, "df_pure": df_pure, "ms_pure": ms_pure,
            "f": f_lof, "p": p_lof}


def grafico_superficie_3d(res):
    s = res["surface"]; f = res["factors"]
    fig = go.Figure(data=[go.Surface(x=s["X"], y=s["Y"], z=s["Z"], colorscale="Viridis",
                                     colorbar=dict(title=res["nome"]))])
    fig.update_layout(scene=dict(
        xaxis_title=f[0]["nome"], yaxis_title=f[1]["nome"] if len(f) > 1 else "",
        zaxis_title=res["nome"]), height=500, margin=dict(l=0, r=0, t=30, b=0))
    return fig


def grafico_contour(res):
    s = res["surface"]; f = res["factors"]
    fig = go.Figure(data=go.Contour(x=s["X"][0], y=s["Y"][:, 0], z=s["Z"],
                                    colorscale="Viridis", contours=dict(showlabels=True),
                                    colorbar=dict(title=res["nome"])))
    fig.add_trace(go.Scatter(x=[res["otimo"]["f1"]],
                             y=[res["otimo"]["f2"] if res["otimo"]["f2"] is not None else 0],
                             mode="markers", marker=dict(size=14, color="white",
                                                         line=dict(color="black", width=2)),
                             name="Ótimo"))
    fig.update_layout(xaxis_title=f[0]["nome"], yaxis_title=f[1]["nome"] if len(f) > 1 else "",
                      height=450, margin=dict(l=0, r=0, t=30, b=0))
    return fig


def grafico_pareto(res):
    labels = res["labels"][1:]; tvals = np.abs(res["tvalues"][1:])
    ordem = np.argsort(tvals)[::-1]
    labels_ord = [labels[i] for i in ordem]; tvals_ord = [tvals[i] for i in ordem]
    fig = go.Figure(go.Bar(x=tvals_ord, y=labels_ord, orientation="h",
                           marker_color=[GOAL_COLOR.get(res["objetivo"], "#4f46e5")
                                         if t > 2 else "#94a3b8" for t in tvals_ord]))
    fig.add_vline(x=2.0, line_dash="dash", line_color="#ef4444", annotation_text="t≈2")
    fig.update_layout(xaxis_title="|t|", height=350, margin=dict(l=0, r=0, t=30, b=0),
                      yaxis=dict(autorange="reversed"))
    return fig


def grafico_pred_obs(res):
    obs = res["observed"]; pred = res["fitted"]
    lo, hi = min(obs.min(), pred.min()), max(obs.max(), pred.max())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pred, y=obs, mode="markers",
                             marker=dict(size=10, color=GOAL_COLOR.get(res["objetivo"], "#4f46e5")),
                             name="Corridas"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                             line=dict(dash="dash", color="#94a3b8"), name="Ideal"))
    fig.update_layout(xaxis_title="Predito", yaxis_title="Observado",
                      height=400, margin=dict(l=0, r=0, t=30, b=0))
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# INTERPRETAÇÃO VIA API CLAUDE (compartilhada entre DoE e BO)
# ─────────────────────────────────────────────────────────────────────────────
def chamar_claude(prompt):
    """Chama a API Claude e devolve o texto, ou uma mensagem de erro amigável."""
    try:
        import anthropic
    except ImportError:
        return "⚠️ Biblioteca 'anthropic' não instalada."
    api_key = st.secrets.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return "⚠️ Chave da API não configurada. Veja o guia de deploy (secrets)."
    try:
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=1000,
            messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text
    except Exception as e:
        return f"⚠️ Erro ao chamar a API: {e}"


def interpretar_doe(res, factors):
    coefs = "\n".join(f"  {lbl}: {c:.4f} (t={t:.2f}, p={p:.4f})"
                      for lbl, c, t, p in zip(res["labels"], res["coef"],
                                              res["tvalues"], res["pvalues"]))
    fatores_txt = "; ".join(f"{f['nome']}" + (f" ({f['unidade']})" if f["unidade"] else "")
                            + f" [{f['baixo']} a {f['alto']}]" for f in factors)
    lof_txt = ""
    if res["lack_of_fit"]:
        l = res["lack_of_fit"]; lof_txt = f"\n- Falta de ajuste: F={l['f']:.2f}, p={l['p']:.4f}"
    prompt = f"""Você é um especialista em Planejamento de Experimentos (DoE) e química de processos.
Analise os resultados de regressão abaixo e escreva um relatório técnico conciso em português,
usando exatamente estas quatro seções com cabeçalhos em negrito markdown:

**Avaliação geral do modelo**
**Efeitos e interações principais**
**Limitações e pontos de atenção**
**Recomendações para próximos passos**

Resultados:
- Resposta: {res['nome']}{f" ({res['unidade']})" if res['unidade'] else ""} | Objetivo: {res['objetivo']}
- Fatores: {fatores_txt}
- R² = {res['r2']*100:.1f}% | R² ajustado = {res['r2_adj']*100:.1f}% | F = {res['fvalue']:.2f} (p={res['f_pvalue']:.4f})
- n = {res['n']} corridas, p = {res['p']} termos{lof_txt}
- Coeficientes (codificados):
{coefs}
- Ótimo previsto: {factors[0]['nome']}={res['otimo']['f1']:.2f}""" + \
        (f", {factors[1]['nome']}={res['otimo']['f2']:.2f}" if res['otimo']['f2'] is not None else "") + \
        f" -> {res['nome']}={res['otimo']['valor']:.3f}\n\nSeja específico e quantitativo."
    return chamar_claude(prompt)

# ─────────────────────────────────────────────────────────────────────────────
# EXPORTAÇÃO — WORD e EXCEL (DoE)
# ─────────────────────────────────────────────────────────────────────────────
def exportar_word(meta, design_type, factors, responses, matrix, results):
    doc = Document()
    t = doc.add_heading("Relatório de Planejamento de Experimentos (DoE)", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for chave, val in [("Reação/Descrição", meta.get("reacao")),
                       ("Operador", meta.get("operador")),
                       ("Instituição", meta.get("instituicao"))]:
        p = doc.add_paragraph(); p.add_run(chave + ": ").bold = True; p.add_run(val or "—")
    p = doc.add_paragraph(); p.add_run("Data: ").bold = True
    p.add_run(datetime.now().strftime("%d/%m/%Y %H:%M"))
    p.add_run("     Tipo: ").bold = True; p.add_run(design_type)

    doc.add_heading("Fatores", level=1)
    tb = doc.add_table(rows=1, cols=5); tb.style = "Light Grid Accent 1"
    for i, h in enumerate(["#", "Fator", "Unidade", "Baixo (−1)", "Alto (+1)"]):
        tb.rows[0].cells[i].text = h
    for i, f in enumerate(factors, 1):
        r = tb.add_row().cells
        r[0].text = str(i); r[1].text = f["nome"]; r[2].text = f["unidade"] or "—"
        r[3].text = str(f["baixo"]); r[4].text = str(f["alto"])

    doc.add_heading("Respostas", level=1)
    tb = doc.add_table(rows=1, cols=4); tb.style = "Light Grid Accent 1"
    for i, h in enumerate(["#", "Resposta", "Unidade", "Objetivo"]):
        tb.rows[0].cells[i].text = h
    for i, rr in enumerate(responses, 1):
        r = tb.add_row().cells
        r[0].text = str(i); r[1].text = rr["nome"]; r[2].text = rr["unidade"] or "—"
        r[3].text = rr["objetivo"]

    if matrix is not None:
        doc.add_heading("Matriz experimental", level=1)
        cols = ["Run", "Tipo"] + [f["nome"] for f in factors] + [r["nome"] for r in responses]
        tb = doc.add_table(rows=1, cols=len(cols)); tb.style = "Light Grid Accent 1"
        for i, c in enumerate(cols): tb.rows[0].cells[i].text = c
        for _, linha in matrix.iterrows():
            r = tb.add_row().cells
            for i, c in enumerate(cols):
                r[i].text = "—" if pd.isna(linha[c]) else str(linha[c])

    if results:
        for res in results.values():
            if res.get("erro"): continue
            doc.add_heading(f"Análise — {res['nome']}", level=1)
            p = doc.add_paragraph()
            p.add_run(f"R² = {res['r2']*100:.1f}%   |   ").bold = True
            p.add_run(f"R² ajustado = {res['r2_adj']*100:.1f}%   |   ")
            p.add_run(f"F = {res['fvalue']:.2f} (p = {res['f_pvalue']:.4f})")
            doc.add_heading("Coeficientes", level=2)
            tb = doc.add_table(rows=1, cols=5); tb.style = "Light Grid Accent 1"
            for i, h in enumerate(["Termo", "Coef.", "Erro", "t", "p"]):
                tb.rows[0].cells[i].text = h
            for lbl, c, se, tv, pv in zip(res["labels"], res["coef"], res["se"],
                                          res["tvalues"], res["pvalues"]):
                r = tb.add_row().cells
                r[0].text = lbl; r[1].text = f"{c:.4f}"; r[2].text = f"{se:.4f}"
                r[3].text = f"{tv:.3f}"; r[4].text = f"{pv:.4f}"
            if res["lack_of_fit"]:
                l = res["lack_of_fit"]; p = doc.add_paragraph()
                p.add_run("Falta de ajuste: ").bold = True
                sig = "significativa (atenção)" if l["p"] < 0.05 else "não significativa (bom)"
                p.add_run(f"F={l['f']:.2f}, p={l['p']:.4f} — {sig}")
            o = res["otimo"]; p = doc.add_paragraph()
            p.add_run("Ótimo previsto: ").bold = True
            txt = f"{factors[0]['nome']} = {o['f1']:.2f}"
            if o["f2"] is not None: txt += f", {factors[1]['nome']} = {o['f2']:.2f}"
            txt += f"  →  {res['nome']} = {o['valor']:.3f}"; p.add_run(txt)
            try:
                for fig_func, tg in [(grafico_contour, "Superfície"), (grafico_pareto, "Pareto")]:
                    img = fig_func(res).to_image(format="png", width=700, height=450)
                    doc.add_heading(tg, level=2); doc.add_picture(io.BytesIO(img), width=Inches(5.5))
            except Exception:
                doc.add_paragraph("(Gráficos requerem o pacote 'kaleido'.)")
            interp = st.session_state.get(f"interp_{res['nome']}")
            if interp:
                doc.add_heading("Interpretação", level=2)
                for linha in interp.split("\n"): doc.add_paragraph(linha)
    buf = io.BytesIO(); doc.save(buf); return buf.getvalue()


def exportar_excel(meta, design_type, factors, responses, matrix, results):
    wb = Workbook()
    hfill = PatternFill("solid", fgColor="4F46E5"); hfont = Font(color="FFFFFF", bold=True)
    def cab(ws, n):
        for c in range(1, n+1):
            cell = ws.cell(row=1, column=c); cell.fill = hfill; cell.font = hfont
            cell.alignment = Alignment(horizontal="center")
    ws = wb.active; ws.title = "Planejamento"
    ws.append(["DoE LabBook — Planejamento"]); ws["A1"].font = Font(bold=True, size=14)
    ws.append([]); ws.append(["Reação", meta.get("reacao") or "—"])
    ws.append(["Operador", meta.get("operador") or "—"])
    ws.append(["Instituição", meta.get("instituicao") or "—"])
    ws.append(["Data", datetime.now().strftime("%d/%m/%Y %H:%M")])
    ws.append(["Tipo", design_type]); ws.append([]); ws.append(["Fatores"])
    ws.append(["Nome", "Unidade", "Baixo", "Alto"])
    for f in factors: ws.append([f["nome"], f["unidade"] or "—", f["baixo"], f["alto"]])
    ws.append([]); ws.append(["Respostas"]); ws.append(["Nome", "Unidade", "Objetivo"])
    for r in responses: ws.append([r["nome"], r["unidade"] or "—", r["objetivo"]])
    if matrix is not None:
        ws = wb.create_sheet("Matriz")
        cols = ["Run", "Tipo"] + [f["nome"] for f in factors] + \
               [f"{f['nome']} (cod)" for f in factors] + [r["nome"] for r in responses]
        ws.append(cols); cab(ws, len(cols))
        for _, linha in matrix.iterrows():
            ws.append([None if pd.isna(linha[c]) else linha[c] for c in cols])
    if results:
        for res in results.values():
            if res.get("erro"): continue
            ws = wb.create_sheet(f"Coef_{res['nome']}"[:31])
            ws.append(["Termo", "Coef.", "Erro", "t", "p"]); cab(ws, 5)
            for lbl, c, se, tv, pv in zip(res["labels"], res["coef"], res["se"],
                                          res["tvalues"], res["pvalues"]):
                ws.append([lbl, round(c, 4), round(se, 4), round(tv, 3), round(pv, 4)])
            ws.append([]); ws.append(["R²", round(res["r2"], 4)])
            ws.append(["R² ajustado", round(res["r2_adj"], 4)])
            ws.append(["F", round(res["fvalue"], 3)])
    buf = io.BytesIO(); wb.save(buf); return buf.getvalue()

# ─────────────────────────────────────────────────────────────────────────────
# ══════════════ SEÇÃO 2 — MOTOR DA OTIMIZAÇÃO BAYESIANA ════════════════════
# ─────────────────────────────────────────────────────────────────────────────

def normalizar_X(X, bounds):
    """Escala cada fator de [min,max] para [0,1] — o GP trabalha melhor assim."""
    X = np.atleast_2d(X).astype(float)
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    return (X - lo) / (hi - lo + 1e-12)


def desnormalizar_X(Xn, bounds):
    """Volta de [0,1] para a escala real dos fatores."""
    Xn = np.atleast_2d(Xn).astype(float)
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    return Xn * (hi - lo) + lo


def ajustar_gp(X, y, bounds):
    """
    Ajusta o Processo Gaussiano. X em escala real; internamente normalizamos.
    Kernel: Constante × Matérn(nu=2.5) — padrão para superfícies físicas suaves.
    normalize_y=True para lidar com escalas arbitrárias de resposta.
    """
    Xn = normalizar_X(X, bounds)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=[1.0]*len(bounds),
                                                       length_scale_bounds=(1e-2, 1e2), nu=2.5)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True,
                                  n_restarts_optimizer=5, random_state=42)
    gp.fit(Xn, np.asarray(y, dtype=float))
    return gp


def expected_improvement(Xn_cand, gp, y_best, objetivo, xi=0.01):
    """
    Expected Improvement. Internamente tudo é tratado como MAXIMIZAÇÃO;
    se o objetivo é minimizar, invertemos o sinal de y antes de chamar.
    """
    mu, sigma = gp.predict(Xn_cand, return_std=True)
    sigma = sigma.reshape(-1)
    mu = mu.reshape(-1)
    with np.errstate(divide="warn"):
        imp = mu - y_best - xi
        Z = imp / (sigma + 1e-9)
        ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        ei[sigma < 1e-9] = 0.0
    return ei


def sugerir_proximo(X, y, bounds, objetivo, n_cand=6000, xi=0.01, seed=None):
    """
    Sugere o próximo ponto maximizando o Expected Improvement por amostragem
    aleatória densa no espaço (robusto e simples, sem otimizador contínuo).
    Retorna (ponto_real, ei_no_ponto, gp_ajustado, y_orientado).
    """
    X = np.atleast_2d(X).astype(float)
    y = np.asarray(y, dtype=float)
    # Orienta para maximização
    y_orient = y if objetivo != "Minimizar" else -y
    gp = ajustar_gp(X, y_orient, bounds)
    y_best = np.max(y_orient)

    rng = np.random.default_rng(seed)
    # Amostra candidatos em [0,1]^d e avalia EI
    Xn_cand = rng.random((n_cand, len(bounds)))
    ei = expected_improvement(Xn_cand, gp, y_best, objetivo, xi=xi)
    idx = int(np.argmax(ei))
    ponto_real = desnormalizar_X(Xn_cand[idx], bounds).ravel()
    return ponto_real, float(ei[idx]), gp, y_orient


def prever_no_ponto(gp, ponto_real, bounds, objetivo):
    """Média e desvio previstos pelo GP num ponto (na escala real da resposta)."""
    Xn = normalizar_X(ponto_real, bounds)
    mu, sigma = gp.predict(Xn, return_std=True)
    mu = float(mu[0]); sigma = float(sigma[0])
    if objetivo == "Minimizar":
        mu = -mu  # desfaz a orientação
    return mu, sigma


def grafico_convergencia(historico, objetivo):
    """Melhor valor observado ao longo das iterações."""
    if not historico:
        return None
    ys = [h["y"] for h in historico]
    melhores = []
    for i in range(len(ys)):
        parcial = ys[:i+1]
        melhores.append(min(parcial) if objetivo == "Minimizar" else max(parcial))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(1, len(ys)+1)), y=ys, mode="markers",
                             name="Observado", marker=dict(size=9, color="#94a3b8")))
    fig.add_trace(go.Scatter(x=list(range(1, len(ys)+1)), y=melhores, mode="lines+markers",
                             name="Melhor até aqui",
                             line=dict(color=GOAL_COLOR.get(objetivo, "#4f46e5"), width=3)))
    fig.update_layout(xaxis_title="Iteração", yaxis_title="Resposta",
                      height=380, margin=dict(l=0, r=0, t=30, b=0))
    return fig


def interpretar_bo(bo, ponto, mu, sigma, ei):
    """Pede ao Claude para explicar por que aquele ponto foi sugerido."""
    fatores_txt = ", ".join(f"{f['nome']}={v:.3f} {f['unidade']}"
                            for f, v in zip(bo["factors"], ponto))
    hist_txt = "\n".join(
        f"  {i+1}. " + ", ".join(f"{f['nome']}={x:.3f}" for f, x in zip(bo["factors"], h["x"]))
        + f" -> {h['y']:.3f}" for i, h in enumerate(bo["historico"]))
    melhor = (min if bo["objetivo"] == "Minimizar" else max)(
        (h["y"] for h in bo["historico"]), default=None)
    prompt = f"""Você é um especialista em otimização bayesiana de reações químicas.
O modelo (Processo Gaussiano) sugeriu o próximo experimento a ser realizado.
Explique em português, de forma concisa (máximo 3 parágrafos curtos), POR QUE este
ponto foi sugerido — em termos de exploração (alta incerteza) versus explotação
(alta média prevista). Não invente dados; baseie-se apenas nos números abaixo.

- Objetivo: {bo['objetivo']} a resposta "{bo['resposta']}"
- Melhor resultado até agora: {melhor:.3f}
- Ponto sugerido: {fatores_txt}
- Previsão do modelo nesse ponto: média = {mu:.3f}, incerteza (desvio) = {sigma:.3f}
- Expected Improvement = {ei:.4f}
- Histórico de experimentos:
{hist_txt}

Comente se a sugestão está mais para exploração ou explotação, e o que o usuário
deve observar ao rodar essa condição."""
    return chamar_claude(prompt)


def bo_estado_para_json(bo):
    """Serializa o estado da BO para download (.json)."""
    export = {
        "resposta": bo["resposta"], "objetivo": bo["objetivo"],
        "fonte": bo["fonte"],
        "factors": bo["factors"],
        "historico": [{"x": list(map(float, h["x"])), "y": float(h["y"]),
                       "ref": h.get("ref", "")} for h in bo["historico"]],
        "sugestao": (list(map(float, bo["sugestao"])) if bo.get("sugestao") is not None else None),
        "exportado_em": datetime.now().isoformat(),
    }
    return json.dumps(export, indent=2, ensure_ascii=False).encode("utf-8")


def bo_json_para_estado(raw):
    """Reconstrói o estado da BO a partir de um JSON importado."""
    d = json.loads(raw)
    return {
        "resposta": d["resposta"], "objetivo": d["objetivo"],
        "fonte": d.get("fonte", "importado"),
        "factors": d["factors"],
        "historico": [{"x": np.array(h["x"], dtype=float), "y": float(h["y"]),
                       "ref": h.get("ref", "")} for h in d["historico"]],
        "sugestao": (np.array(d["sugestao"], dtype=float)
                     if d.get("sugestao") is not None else None),
    }

# ─────────────────────────────────────────────────────────────────────────────
# TESTE DE SANIDADE — valida a BO com um ótimo conhecido
# ─────────────────────────────────────────────────────────────────────────────
def teste_sanidade_bo():
    """
    Otimiza uma função conhecida f(x1,x2) = -(x1-3)^2 - (x2-7)^2 + 10,
    cujo máximo é 10 em (3, 7). Roda algumas iterações e verifica se a BO
    se aproxima. Retorna (sucesso, distancia, melhor_ponto, melhor_valor).
    """
    def f(x):
        return -((x[0]-3.0)**2) - ((x[1]-7.0)**2) + 10.0
    bounds = [(0.0, 10.0), (0.0, 10.0)]
    rng = np.random.default_rng(0)
    X = rng.uniform([0, 0], [10, 10], size=(4, 2))
    y = np.array([f(xi) for xi in X])
    for _ in range(15):
        ponto, _, _, _ = sugerir_proximo(X, y, bounds, "Maximizar", n_cand=3000, seed=1)
        X = np.vstack([X, ponto]); y = np.append(y, f(ponto))
    idx = int(np.argmax(y))
    melhor_ponto = X[idx]; melhor_valor = float(y[idx])
    dist = float(np.sqrt((melhor_ponto[0]-3)**2 + (melhor_ponto[1]-7)**2))
    sucesso = dist < 1.0  # chegou a menos de 1 unidade do ótimo real
    return sucesso, dist, melhor_ponto, melhor_valor

# ─────────────────────────────────────────────────────────────────────────────
# ══════════════════════════ INTERFACE ═══════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
st.title("🧪 DoE LabBook")
st.caption("Planejamento de Experimentos · Superfície de Resposta · Otimização Bayesiana")

with st.expander("📋 Informações do experimento", expanded=False):
    c1, c2, c3 = st.columns(3)
    st.session_state["meta"]["reacao"] = c1.text_input("Reação / descrição", st.session_state["meta"]["reacao"])
    st.session_state["meta"]["operador"] = c2.text_input("Operador", st.session_state["meta"]["operador"])
    st.session_state["meta"]["instituicao"] = c3.text_input("Instituição", st.session_state["meta"]["instituicao"])

# Abas principais
aba_doe, aba_bo = st.tabs(["📊 DoE clássico", "🎯 Otimização Bayesiana"])

# ═════════════════════════════ ABA DoE ══════════════════════════════════════
with aba_doe:
    st.header("1 — Tipo de planejamento")
    c1, c2 = st.columns([2, 1])
    st.session_state["design_type"] = c1.radio(
        "Planejamento:", ["Fatorial Completo (2k)", "CCD (face-centered)"], horizontal=True,
        index=0 if st.session_state["design_type"].startswith("Fatorial") else 1)
    if st.session_state["design_type"].startswith("CCD"):
        st.session_state["center_points"] = c2.slider("Replicatas do ponto central", 1, 5,
                                                       st.session_state["center_points"])

    st.header("2 — Fatores")
    n_fat = st.number_input("Número de fatores", 2, 5, st.session_state["n_factors"], key="nf_input")
    while len(st.session_state["factors"]) < n_fat:
        i = len(st.session_state["factors"]) + 1
        st.session_state["factors"].append({"nome": f"Fator {i}", "unidade": "", "baixo": 0.0, "alto": 0.0})
    st.session_state["factors"] = st.session_state["factors"][:n_fat]
    st.session_state["n_factors"] = n_fat
    for i, f in enumerate(st.session_state["factors"]):
        c1, c2, c3, c4 = st.columns([3, 1.5, 1.5, 1.5])
        f["nome"] = c1.text_input("Nome", f["nome"], key=f"fn_{i}")
        f["unidade"] = c2.text_input("Unidade", f["unidade"], key=f"fu_{i}", placeholder="ex: °C")
        f["baixo"] = c3.number_input("Baixo (−1)", value=float(f["baixo"]), key=f"fb_{i}", format="%.4f")
        f["alto"] = c4.number_input("Alto (+1)", value=float(f["alto"]), key=f"fa_{i}", format="%.4f")

    st.header("3 — Respostas")
    n_resp = st.number_input("Número de respostas", 1, 5, st.session_state["n_responses"], key="nr_input")
    while len(st.session_state["responses"]) < n_resp:
        i = len(st.session_state["responses"]) + 1
        st.session_state["responses"].append({"nome": f"Resposta {i}", "unidade": "", "objetivo": "Maximizar"})
    st.session_state["responses"] = st.session_state["responses"][:n_resp]
    st.session_state["n_responses"] = n_resp
    for i, r in enumerate(st.session_state["responses"]):
        c1, c2, c3 = st.columns([3, 1.5, 2])
        r["nome"] = c1.text_input("Nome", r["nome"], key=f"rn_{i}")
        r["unidade"] = c2.text_input("Unidade", r["unidade"], key=f"ru_{i}", placeholder="ex: %")
        r["objetivo"] = c3.selectbox("Objetivo", ["Maximizar", "Minimizar", "Alvo"],
                                     index=["Maximizar", "Minimizar", "Alvo"].index(r["objetivo"]),
                                     key=f"ro_{i}")

    st.divider()
    if st.button("🔬 Gerar matriz experimental", type="primary", use_container_width=True):
        if any(f["baixo"] == f["alto"] for f in st.session_state["factors"]):
            st.error("Cada fator precisa ter níveis baixo e alto diferentes.")
        else:
            st.session_state["matrix"] = gerar_matriz(
                st.session_state["design_type"], st.session_state["factors"],
                st.session_state["responses"], st.session_state["center_points"])
            st.session_state["results"] = None
            st.success(f"Matriz gerada com {len(st.session_state['matrix'])} corridas.")

    if st.session_state["matrix"] is not None:
        st.header("4 — Matriz experimental e resultados")
        st.caption("Preencha as respostas obtidas. Os valores dos fatores são os reais.")
        factors = st.session_state["factors"]; responses = st.session_state["responses"]
        cols_vis = ["Run", "Tipo"] + [f["nome"] for f in factors] + [r["nome"] for r in responses]
        df_edit = st.session_state["matrix"][cols_vis].copy()
        col_config = {"Run": st.column_config.NumberColumn(disabled=True),
                      "Tipo": st.column_config.TextColumn(disabled=True)}
        for f in factors:
            col_config[f["nome"]] = st.column_config.NumberColumn(disabled=True)
        editado = st.data_editor(df_edit, column_config=col_config,
                                 use_container_width=True, hide_index=True, key="editor_matriz")
        if st.button("📊 Analisar — ajustar modelo e gerar superfícies",
                     type="primary", use_container_width=True):
            for r in responses:
                st.session_state["matrix"][r["nome"]] = editado[r["nome"]].values
            resultados = {}
            for r in responses:
                resultados[r["nome"]] = analisar_resposta(
                    st.session_state["matrix"], factors, r, st.session_state["design_type"])
            st.session_state["results"] = resultados

    if st.session_state.get("results"):
        st.header("Resultados da análise")
        for nome_resp, res in st.session_state["results"].items():
            st.subheader(f"📈 {nome_resp}")
            if res.get("erro"):
                st.error(res["erro"]); continue
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("R²", f"{res['r2']*100:.1f}%"); c2.metric("R² ajustado", f"{res['r2_adj']*100:.1f}%")
            c3.metric("F", f"{res['fvalue']:.2f}"); c4.metric("p-valor (F)", f"{res['f_pvalue']:.4f}")
            if res["lack_of_fit"]:
                l = res["lack_of_fit"]
                if l["p"] < 0.05:
                    st.warning(f"⚠️ Falta de ajuste significativa (F={l['f']:.2f}, p={l['p']:.4f}).")
                else:
                    st.info(f"✓ Falta de ajuste não significativa (F={l['f']:.2f}, p={l['p']:.4f}).")
            st.markdown("**Coeficientes do modelo**")
            df_coef = pd.DataFrame({"Termo": res["labels"], "Coeficiente": res["coef"],
                                    "Erro padrão": res["se"], "t": res["tvalues"], "p-valor": res["pvalues"]})
            st.dataframe(df_coef.style.format({"Coeficiente": "{:.4f}", "Erro padrão": "{:.4f}",
                                               "t": "{:.3f}", "p-valor": "{:.4f}"}),
                         use_container_width=True, hide_index=True)
            t1, t2, t3, t4 = st.tabs(["Superfície 3D", "Contour", "Pareto", "Predito vs Observado"])
            with t1: st.plotly_chart(grafico_superficie_3d(res), use_container_width=True)
            with t2: st.plotly_chart(grafico_contour(res), use_container_width=True)
            with t3: st.plotly_chart(grafico_pareto(res), use_container_width=True)
            with t4: st.plotly_chart(grafico_pred_obs(res), use_container_width=True)
            o = res["otimo"]
            txt = f"**{factors[0]['nome']}** = {o['f1']:.2f}"
            if o["f2"] is not None: txt += f"  ·  **{factors[1]['nome']}** = {o['f2']:.2f}"
            txt += f"  →  **{res['nome']}** = {o['valor']:.3f}"
            st.success(f"🎯 Ótimo previsto ({res['objetivo']}): {txt}")
            if st.button(f"🤖 Gerar interpretação (Claude) — {nome_resp}", key=f"btn_interp_{nome_resp}"):
                with st.spinner("Analisando com Claude…"):
                    st.session_state[f"interp_{nome_resp}"] = interpretar_doe(res, factors)
            if st.session_state.get(f"interp_{nome_resp}"):
                st.markdown("**🤖 Interpretação (Claude)**")
                st.markdown(st.session_state[f"interp_{nome_resp}"])
            st.divider()

        st.header("Exportar")
        c1, c2 = st.columns(2)
        c1.download_button("📄 Baixar relatório Word (.docx)",
            exportar_word(st.session_state["meta"], st.session_state["design_type"],
                          st.session_state["factors"], st.session_state["responses"],
                          st.session_state["matrix"], st.session_state["results"]),
            file_name="relatorio_doe.docx", use_container_width=True)
        c2.download_button("📊 Baixar planilha Excel (.xlsx)",
            exportar_excel(st.session_state["meta"], st.session_state["design_type"],
                           st.session_state["factors"], st.session_state["responses"],
                           st.session_state["matrix"], st.session_state["results"]),
            file_name="dados_doe.xlsx", use_container_width=True)
    elif st.session_state["matrix"] is not None:
        st.header("Exportar")
        st.caption("Sem resultados ainda — você pode exportar o planejamento em branco.")
        c1, c2 = st.columns(2)
        c1.download_button("📄 Baixar planejamento Word",
            exportar_word(st.session_state["meta"], st.session_state["design_type"],
                          st.session_state["factors"], st.session_state["responses"],
                          st.session_state["matrix"], None),
            file_name="planejamento_doe.docx", use_container_width=True)
        c2.download_button("📊 Baixar planejamento Excel",
            exportar_excel(st.session_state["meta"], st.session_state["design_type"],
                           st.session_state["factors"], st.session_state["responses"],
                           st.session_state["matrix"], None),
            file_name="planejamento_doe.xlsx", use_container_width=True)

# ═══════════════════════ ABA OTIMIZAÇÃO BAYESIANA ═══════════════════════════
with aba_bo:
    st.header("🎯 Otimização Bayesiana sequencial")
    st.caption("Sugere o próximo experimento com base em tudo que já foi observado. "
               "Ideal para reações caras onde cada corrida conta.")

    bo = st.session_state["bo"]

    # ─── Estado inicial: escolher a fonte de dados ───────────────────────────
    if bo is None:
        st.markdown("#### Importar dados do DoE fatorial?")
        st.write("Se você já rodou o DoE (com a literatura incorporada na partida), "
                 "pode trazer aquelas corridas como ponto de partida. Caso contrário, "
                 "insira dados da literatura manualmente.")
        c1, c2 = st.columns(2)
        importar = c1.button("✅ Sim — importar do DoE", use_container_width=True)
        manual = c2.button("✍️ Não — inserir da literatura", use_container_width=True)

        # Opção de retomar de um JSON salvo
        st.markdown("— ou —")
        up = st.file_uploader("↩️ Retomar sessão salva (.json)", type="json", key="bo_upload_init")
        if up is not None:
            try:
                st.session_state["bo"] = bo_json_para_estado(up.read())
                st.success("Sessão restaurada."); st.rerun()
            except Exception as e:
                st.error(f"Não foi possível ler o arquivo: {e}")

        if importar:
            # Verifica se há DoE com dados
            mat = st.session_state.get("matrix")
            resp_list = st.session_state.get("responses", [])
            if mat is None:
                st.warning("Nenhum DoE encontrado. Rode o DoE primeiro ou escolha "
                           "'inserir da literatura'.")
            else:
                # Usa a primeira resposta com ao menos alguns valores preenchidos
                resp = resp_list[0]
                fatores = st.session_state["factors"]
                # Recupera valores editados: precisamos dos dados já salvos na matrix
                df = mat.dropna(subset=[resp["nome"]]).copy()
                if len(df) < 3:
                    st.warning(f"O DoE tem apenas {len(df)} corrida(s) com resposta "
                               f"preenchida. A BO precisa de ao menos 3. Preencha mais "
                               f"dados no DoE ou use a inserção manual.")
                else:
                    factors_bo = [{"nome": f["nome"], "unidade": f["unidade"],
                                   "min": float(f["baixo"]), "max": float(f["alto"])}
                                  for f in fatores]
                    historico = []
                    for _, row in df.iterrows():
                        x = np.array([float(row[f["nome"]]) for f in fatores])
                        historico.append({"x": x, "y": float(row[resp["nome"]]), "ref": "DoE"})
                    st.session_state["bo"] = {
                        "resposta": resp["nome"], "objetivo": resp["objetivo"],
                        "fonte": "DoE", "factors": factors_bo,
                        "historico": historico, "sugestao": None}
                    st.rerun()

        if manual:
            st.session_state["bo"] = {
                "resposta": "", "objetivo": "Maximizar", "fonte": "literatura",
                "factors": [], "historico": [], "sugestao": None, "config_ok": False}
            st.rerun()

        # Teste de sanidade (validação da BO)
        with st.expander("🔧 Validação técnica (teste de sanidade da BO)"):
            st.write("Otimiza uma função com máximo conhecido em (3, 7) para confirmar "
                     "que o algoritmo converge corretamente.")
            if st.button("Rodar teste de sanidade"):
                with st.spinner("Otimizando função de teste…"):
                    ok, dist, ponto, valor = teste_sanidade_bo()
                if ok:
                    st.success(f"✓ Passou. Melhor ponto encontrado: "
                               f"({ponto[0]:.2f}, {ponto[1]:.2f}), valor={valor:.3f}. "
                               f"Distância do ótimo real: {dist:.3f} (< 1.0).")
                else:
                    st.error(f"✗ Não convergiu bem. Distância={dist:.3f}. "
                             f"Verifique a instalação do scikit-learn.")

    # ─── Ramo LITERATURA: configurar fatores + resposta ──────────────────────
    elif bo["fonte"] == "literatura" and not bo.get("config_ok"):
        st.markdown("#### Etapa 1 — Definir a resposta e os fatores")
        c1, c2 = st.columns([2, 1])
        bo["resposta"] = c1.text_input("Nome da resposta a otimizar", bo["resposta"],
                                       placeholder="ex: Rendimento")
        bo["objetivo"] = c2.selectbox("Objetivo", ["Maximizar", "Minimizar"],
                                      index=0 if bo["objetivo"] == "Maximizar" else 1)

        n_fat_bo = st.number_input("Número de fatores", 1, 6, max(1, len(bo["factors"]) or 2))
        while len(bo["factors"]) < n_fat_bo:
            i = len(bo["factors"]) + 1
            bo["factors"].append({"nome": f"Fator {i}", "unidade": "", "min": 0.0, "max": 0.0})
        bo["factors"] = bo["factors"][:n_fat_bo]

        st.caption("Defina o intervalo de busca de cada fator (mínimo e máximo).")
        for i, f in enumerate(bo["factors"]):
            c1, c2, c3, c4 = st.columns([3, 1.5, 1.5, 1.5])
            f["nome"] = c1.text_input("Nome", f["nome"], key=f"bofn_{i}")
            f["unidade"] = c2.text_input("Unidade", f["unidade"], key=f"bofu_{i}", placeholder="ex: °C")
            f["min"] = c3.number_input("Mínimo", value=float(f["min"]), key=f"bomin_{i}", format="%.4f")
            f["max"] = c4.number_input("Máximo", value=float(f["max"]), key=f"bomax_{i}", format="%.4f")

        if st.button("Avançar para os dados da literatura →", type="primary"):
            if not bo["resposta"]:
                st.error("Dê um nome à resposta.")
            elif any(f["min"] >= f["max"] for f in bo["factors"]):
                st.error("Cada fator precisa de mínimo menor que o máximo.")
            else:
                bo["config_ok"] = True; st.rerun()

        if st.button("↩️ Cancelar / trocar fonte"):
            st.session_state["bo"] = None; st.rerun()

    # ─── Ramo LITERATURA: preencher tabela de dados ──────────────────────────
    elif bo["fonte"] == "literatura" and bo.get("config_ok") and not bo["historico"]:
        st.markdown("#### Etapa 2 — Dados iniciais da literatura")
        st.caption("Cada linha é uma condição real publicada. A coluna Referência é "
                   "opcional, mas recomendada para rastreabilidade.")
        # Monta um DataFrame vazio com as colunas dos fatores + resposta + referência
        cols = [f["nome"] for f in bo["factors"]] + [bo["resposta"], "Referência"]
        df_init = pd.DataFrame([{c: (None if c != "Referência" else "") for c in cols}
                                for _ in range(4)])
        editado = st.data_editor(df_init, num_rows="dynamic", use_container_width=True,
                                 hide_index=True, key="bo_lit_editor")

        if st.button("Confirmar dados e iniciar otimização →", type="primary"):
            historico = []
            for _, row in editado.iterrows():
                xs = [row[f["nome"]] for f in bo["factors"]]
                yv = row[bo["resposta"]]
                if any(pd.isna(v) for v in xs) or pd.isna(yv):
                    continue  # ignora linhas incompletas
                historico.append({"x": np.array([float(v) for v in xs]),
                                  "y": float(yv), "ref": str(row.get("Referência", "") or "")})
            if len(historico) < 3:
                st.error(f"Foram lidas {len(historico)} linha(s) completa(s). "
                         f"A BO precisa de ao menos 3 pontos válidos.")
            else:
                bo["historico"] = historico; st.rerun()

        if st.button("↩️ Voltar"):
            bo["config_ok"] = False; st.rerun()

    # ─── LOOP DE OTIMIZAÇÃO (comum a ambas as fontes) ────────────────────────
    else:
        factors_bo = bo["factors"]
        bounds = [(f["min"], f["max"]) for f in factors_bo]
        n = len(bo["historico"])

        # Cabeçalho do estado
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.markdown(f"**Resposta:** {bo['resposta']}  ·  **Objetivo:** {bo['objetivo']}")
        c2.metric("Experimentos", n)
        melhor = (min if bo["objetivo"] == "Minimizar" else max)(h["y"] for h in bo["historico"])
        c3.metric("Melhor valor", f"{melhor:.3f}")

        # Tabela do histórico
        st.markdown("**Histórico de experimentos**")
        df_hist = pd.DataFrame([{**{f["nome"]: h["x"][i] for i, f in enumerate(factors_bo)},
                                 bo["resposta"]: h["y"], "Ref.": h.get("ref", "")}
                                for h in bo["historico"]])
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

        st.divider()

        # Sugerir próximo ponto
        if st.button("🎯 Sugerir próximo experimento", type="primary", use_container_width=True):
            X = np.array([h["x"] for h in bo["historico"]])
            y = np.array([h["y"] for h in bo["historico"]])
            with st.spinner("Ajustando Processo Gaussiano e otimizando aquisição…"):
                ponto, ei, gp, _ = sugerir_proximo(X, y, bounds, bo["objetivo"])
                mu, sigma = prever_no_ponto(gp, ponto, bounds, bo["objetivo"])
            bo["sugestao"] = ponto
            bo["sugestao_info"] = {"mu": mu, "sigma": sigma, "ei": ei}
            st.rerun()

        # Mostra a sugestão atual
        if bo.get("sugestao") is not None:
            info = bo.get("sugestao_info", {})
            st.markdown("#### 🔬 Próximo experimento sugerido")
            cols = st.columns(len(factors_bo))
            for i, f in enumerate(factors_bo):
                cols[i].metric(f"{f['nome']} ({f['unidade']})", f"{bo['sugestao'][i]:.3f}")
            c1, c2 = st.columns(2)
            c1.info(f"Previsão do modelo: **{info.get('mu', 0):.3f}** "
                    f"± {info.get('sigma', 0):.3f}")
            c2.info(f"Expected Improvement: **{info.get('ei', 0):.4f}**")

            # Interpretação Claude
            if st.button("🤖 Por que este ponto? (Claude)"):
                with st.spinner("Consultando Claude…"):
                    bo["interp"] = interpretar_bo(bo, bo["sugestao"],
                                                  info.get("mu", 0), info.get("sigma", 0),
                                                  info.get("ei", 0))
            if bo.get("interp"):
                st.markdown(bo["interp"])

            # Inserir o resultado obtido
            st.markdown("#### Inserir resultado obtido")
            st.caption("Rode a reação nas condições sugeridas e registre a resposta medida.")
            val = st.number_input(f"{bo['resposta']} obtido", value=0.0, format="%.4f",
                                  key="bo_novo_valor")
            if st.button("➕ Adicionar ao histórico", type="primary"):
                bo["historico"].append({"x": np.array(bo["sugestao"], dtype=float),
                                        "y": float(val), "ref": "BO"})
                bo["sugestao"] = None; bo.pop("sugestao_info", None); bo.pop("interp", None)
                st.rerun()

        st.divider()

        # Gráfico de convergência
        st.markdown("**Convergência**")
        fig_conv = grafico_convergencia(bo["historico"], bo["objetivo"])
        if fig_conv:
            st.plotly_chart(fig_conv, use_container_width=True)

        st.divider()

        # Persistência + reset
        c1, c2 = st.columns(2)
        c1.download_button("💾 Salvar sessão (.json)", bo_estado_para_json(bo),
                           file_name=f"bo_{bo['resposta'] or 'sessao'}.json",
                           use_container_width=True)
        if c2.button("↩️ Encerrar / trocar fonte de dados", use_container_width=True):
            st.session_state["bo"] = None; st.rerun()