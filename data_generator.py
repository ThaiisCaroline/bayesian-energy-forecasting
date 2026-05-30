"""
=============================================================================
ESTUDO DE CASO: IA Probabilística para Previsão de Consumo de Energia
Módulo: data_generator.py
Descrição: Gera dados sintéticos realistas de clima + consumo de energia
=============================================================================
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_climate_energy_data(n_hours: int = 2160, seed: int = 42) -> pd.DataFrame:
    """
    Gera um dataset sintético de consumo de energia baseado em variáveis climáticas.

    Parâmetros:
        n_hours  : número de horas de dados (padrão = 90 dias = 2160 horas)
        seed     : semente para reprodutibilidade (garante mesmos resultados sempre)

    Retorna:
        DataFrame com colunas de clima e consumo de energia (kWh)
    """
    np.random.seed(seed)  # Garante reprodutibilidade — sem aleatoriedade oculta

    # -------------------------------------------------------------------------
    # 1. EIXO DE TEMPO
    # -------------------------------------------------------------------------
    start_date = datetime(2024, 1, 1)
    datas = [start_date + timedelta(hours=i) for i in range(n_hours)]
    horas = np.array([d.hour for d in datas])         # hora do dia (0–23)
    meses = np.array([d.month for d in datas])         # mês do ano (1–12)
    dia_semana = np.array([d.weekday() for d in datas])  # 0=seg, 6=dom

    # -------------------------------------------------------------------------
    # 2. TEMPERATURA (°C) — padrão sazonal + variação diária + ruído pequeno
    # -------------------------------------------------------------------------
    temp_sazonal = 22 + 10 * np.sin(2 * np.pi * (meses - 1) / 12)
    temp_diaria  = 6  * np.sin(2 * np.pi * (horas - 6) / 24)
    temperatura  = temp_sazonal + temp_diaria + np.random.normal(0, 1.5, n_hours)

    # -------------------------------------------------------------------------
    # 3. UMIDADE RELATIVA (%) — correlação negativa com temperatura
    # -------------------------------------------------------------------------
    umidade = 75 - 0.6 * temperatura + np.random.normal(0, 4, n_hours)
    umidade = np.clip(umidade, 20, 100)  # limita entre 20% e 100%

    # -------------------------------------------------------------------------
    # 4. RADIAÇÃO SOLAR (W/m²) — só existe durante o dia (6h–18h)
    # -------------------------------------------------------------------------
    radiacao_solar = np.maximum(
        0,
        900 * np.sin(np.pi * (horas - 6) / 12) * ((horas >= 6) & (horas <= 18))
    )
    radiacao_solar += np.random.normal(0, 40, n_hours)
    radiacao_solar = np.clip(radiacao_solar, 0, 1050)

    # -------------------------------------------------------------------------
    # 5. VELOCIDADE DO VENTO (m/s)
    # -------------------------------------------------------------------------
    vento = 3 + 2 * np.abs(np.sin(2 * np.pi * horas / 24)) + np.random.exponential(1.5, n_hours)
    vento = np.clip(vento, 0, 20)

    # -------------------------------------------------------------------------
    # 6. EVENTOS CLIMÁTICOS EXTREMOS — ondas de calor e frio (binário)
    # -------------------------------------------------------------------------
    # Simula 5 eventos de onda de calor e 3 de frio nos 90 dias
    onda_calor = np.zeros(n_hours)
    onda_frio  = np.zeros(n_hours)
    # Só gera eventos se houver horas suficientes
    if n_hours > 72:
        for _ in range(5):
            inicio = np.random.randint(0, n_hours - 72)
            onda_calor[inicio:inicio + 72] = 1
    if n_hours > 48:
        for _ in range(3):
            inicio = np.random.randint(0, n_hours - 48)
            onda_frio[inicio:inicio + 48] = 1

    # -------------------------------------------------------------------------
    # 7. CONSUMO DE ENERGIA (kWh) — modelo físico + ruído controlado
    #    Relações causais explícitas (sem "caixa-preta")
    # -------------------------------------------------------------------------
    carga_base      = 120                               # consumo mínimo (kWh)
    efeito_ac       = 3.0 * np.maximum(temperatura - 24, 0)   # ar-condicionado
    efeito_aquec    = 2.5 * np.maximum(18 - temperatura, 0)   # aquecimento
    efeito_solar    = -0.06 * radiacao_solar                   # solar reduz consumo
    efeito_umid     = 0.25 * umidade                           # umidade aumenta carga
    pico_noturno    = 25 * ((horas >= 18) & (horas <= 22)).astype(float)  # pico noturno
    fim_de_semana   = -15 * (dia_semana >= 5).astype(float)    # menos consumo no FDS
    evento_extremo  = 40 * onda_calor + 30 * onda_frio         # eventos climáticos

    # Ruído gaussiano pequeno e controlado (std=7 kWh sobre base de 120+)
    ruido = np.random.normal(0, 7, n_hours)

    consumo = (
        carga_base + efeito_ac + efeito_aquec + efeito_solar
        + efeito_umid + pico_noturno + fim_de_semana + evento_extremo + ruido
    )

    # -------------------------------------------------------------------------
    # 8. MONTA O DATAFRAME FINAL
    # -------------------------------------------------------------------------
    df = pd.DataFrame({
        "datetime":        datas,
        "hora":            horas,
        "mes":             meses,
        "dia_semana":      dia_semana,
        "temperatura":     temperatura.round(2),
        "umidade":         umidade.round(2),
        "radiacao_solar":  radiacao_solar.round(2),
        "vento":           vento.round(2),
        "onda_calor":      onda_calor.astype(int),
        "onda_frio":       onda_frio.astype(int),
        "consumo_kwh":     consumo.round(3),
    })

    return df


if __name__ == "__main__":
    df = generate_climate_energy_data()
    print(f"Dataset gerado: {len(df)} linhas, {df.shape[1]} colunas")
    print(df.describe().T[["mean", "std", "min", "max"]].round(2))
