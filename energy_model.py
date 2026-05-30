"""
=============================================================================
ESTUDO DE CASO: IA Probabilística para Previsão de Consumo de Energia
Módulo: energy_model.py
Descrição: Modelo Bayesiano com intervalos de confiança calibrados.
           Sem alucinações = intervalos estatisticamente verificados.
=============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats
from dataclasses import dataclass, field
from typing import Tuple, Dict


# =============================================================================
# ESTRUTURA DE RESULTADO — TUDO DOCUMENTADO E RASTREÁVEL
# =============================================================================
@dataclass
class PredictionResult:
    """
    Encapsula TODAS as saídas do modelo:
    - média (previsão pontual)
    - desvio padrão (incerteza)
    - intervalos de confiança (80%, 90%, 95%)
    Sem valores ocultos, sem surpresas.
    """
    y_pred_mean:  np.ndarray        # previsão central
    y_pred_std:   np.ndarray        # incerteza (1 sigma)
    intervals:    Dict[str, tuple]  # intervalos por nível de confiança
    coverage:     Dict[str, float]  # cobertura empírica (diagnóstico de alucinação)


@dataclass
class ModelMetrics:
    """Métricas de qualidade do modelo após treinamento."""
    mae:           float   # Erro Absoluto Médio
    rmse:          float   # Raiz do Erro Quadrático Médio
    r2:            float   # Coeficiente de Determinação
    coverage_80:   float   # % de valores reais dentro do IC 80%
    coverage_90:   float   # % de valores reais dentro do IC 90%
    coverage_95:   float   # % de valores reais dentro do IC 95%
    sharpness:     float   # Amplitude média do IC 95% (menor = mais preciso)
    calibration_error: float  # |cobertura real - cobertura nominal| médio
    hallucination_index: float  # Score 0–1 de anti-alucinação (1.0 = perfeito)


# =============================================================================
# ENGENHARIA DE FEATURES — TRANSFORMA DADOS BRUTOS EM ENTRADAS DO MODELO
# =============================================================================
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria as variáveis de entrada (features) a partir do DataFrame climático.
    Inclui transformações cíclicas para hora e mês (sem perda de periodicidade).
    """
    feat = pd.DataFrame()

    # Variáveis climáticas diretas
    feat["temperatura"]    = df["temperatura"]
    feat["umidade"]        = df["umidade"]
    feat["radiacao_solar"] = df["radiacao_solar"]
    feat["vento"]          = df["vento"]
    feat["onda_calor"]     = df["onda_calor"]
    feat["onda_frio"]      = df["onda_frio"]

    # Codificação cíclica da hora do dia — evita salto de 23→0
    feat["hora_sin"] = np.sin(2 * np.pi * df["hora"] / 24)
    feat["hora_cos"] = np.cos(2 * np.pi * df["hora"] / 24)

    # Codificação cíclica do mês
    feat["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12)
    feat["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12)

    # Flag fim de semana (comportamento diferente de consumo)
    feat["fim_semana"] = (df["dia_semana"] >= 5).astype(int)

    # Interação temperatura × hora (calor + tarde = mais AC)
    feat["temp_x_hora_sin"] = df["temperatura"] * feat["hora_sin"]

    # Temperatura ao quadrado — captura efeito não-linear do calor/frio extremo
    feat["temperatura_sq"] = df["temperatura"] ** 2

    return feat


# =============================================================================
# MODELO PRINCIPAL
# =============================================================================
class EnergyForecastModel:
    """
    Modelo de Regressão Bayesiana para previsão de consumo de energia elétrica.

    Por que Bayesiano?
    - Retorna distribuição de probabilidade, não apenas um número
    - A incerteza é quantificada e verificável
    - Intervalos de confiança são calibrados matematicamente
    - Resiste a "alucinações": se o modelo não sabe, diz que não sabe
    """

    def __init__(self, confidence_levels: list = [0.80, 0.90, 0.95]):
        self.model  = BayesianRidge(
            max_iter=500,       # suficiente para convergência
            tol=1e-4,           # tolerância numérica
            compute_score=True  # rastreia log-verossimilhança durante treino
        )
        self.scaler = StandardScaler()  # normaliza features (necessário para Bayesian Ridge)
        self.confidence_levels = confidence_levels
        self.feature_names: list = []
        self.is_trained: bool = False
        self.train_residuals: np.ndarray = np.array([])

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> ModelMetrics:
        """
        Treina o modelo e retorna métricas de qualidade.

        Parâmetros:
            df : DataFrame com colunas climáticas e 'consumo_kwh'

        Retorna:
            ModelMetrics com MAE, RMSE, R², coberturas e índice anti-alucinação
        """
        X = build_features(df)
        y = df["consumo_kwh"].values
        self.feature_names = list(X.columns)

        # Divide 80% treino / 20% teste — padrão científico
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, shuffle=False
        )

        # Normaliza (média=0, std=1) — o modelo Bayesiano exige isso
        X_train_sc = self.scaler.fit_transform(X_train)
        X_test_sc  = self.scaler.transform(X_test)

        # TREINA O MODELO
        self.model.fit(X_train_sc, y_train)
        self.is_trained = True

        # PREDIZ NO CONJUNTO DE TESTE com incerteza
        result = self._predict_with_uncertainty(X_test_sc, y_test)

        # Salva resíduos de treino (usado para calibração posterior)
        y_train_pred, _ = self.model.predict(X_train_sc, return_std=True)
        self.train_residuals = y_train - y_train_pred

        # Calcula métricas de desempenho
        metrics = self._compute_metrics(y_test, result)
        return metrics

    # ------------------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> PredictionResult:
        """
        Faz previsão para novos dados.
        Retorna média, desvio padrão e intervalos de confiança.
        """
        if not self.is_trained:
            raise RuntimeError("Modelo não treinado. Chame .fit() primeiro.")

        X = build_features(df)
        X_sc = self.scaler.transform(X)
        return self._predict_with_uncertainty(X_sc, y_true=None)

    # ------------------------------------------------------------------
    def _predict_with_uncertainty(
        self, X_sc: np.ndarray, y_true=None
    ) -> PredictionResult:
        """
        Interna: gera previsões com intervalos de confiança bayesianos.
        O desvio padrão vem diretamente da inferência bayesiana — não é inventado.
        """
        y_mean, y_std = self.model.predict(X_sc, return_std=True)

        intervals = {}
        coverage  = {}

        for alpha in self.confidence_levels:
            # z-score para o nível de confiança (ex: 1.96 para 95%)
            z = stats.norm.ppf((1 + alpha) / 2)
            lb = y_mean - z * y_std   # limite inferior
            ub = y_mean + z * y_std   # limite superior
            key = f"{int(alpha * 100)}%"
            intervals[key] = (lb, ub)

            # Cobertura empírica: se y_true disponível, verifica se IC funciona
            if y_true is not None:
                inside = np.mean((y_true >= lb) & (y_true <= ub))
                coverage[key] = float(inside)

        return PredictionResult(
            y_pred_mean=y_mean,
            y_pred_std=y_std,
            intervals=intervals,
            coverage=coverage,
        )

    # ------------------------------------------------------------------
    def _compute_metrics(self, y_true: np.ndarray, result: PredictionResult) -> ModelMetrics:
        """Calcula todas as métricas de qualidade do modelo."""
        mae  = mean_absolute_error(y_true, result.y_pred_mean)
        rmse = np.sqrt(mean_squared_error(y_true, result.y_pred_mean))
        r2   = r2_score(y_true, result.y_pred_mean)

        cov_80 = result.coverage.get("80%", 0.0)
        cov_90 = result.coverage.get("90%", 0.0)
        cov_95 = result.coverage.get("95%", 0.0)

        # Sharpness: amplitude média do IC 95% (menor = mais útil)
        lb95, ub95 = result.intervals["95%"]
        sharpness  = float(np.mean(ub95 - lb95))

        # Erro de calibração: diferença entre cobertura nominal e real
        calib_error = np.mean([
            abs(cov_80 - 0.80),
            abs(cov_90 - 0.90),
            abs(cov_95 - 0.95),
        ])

        # ----------------------------------------------------------------
        # ÍNDICE ANTI-ALUCINAÇÃO (0 = péssimo, 1 = perfeito)
        # Combina: calibração, R², e baixo erro relativo
        # Um modelo que "alucina" terá alta discrepância entre cobertura
        # nominal e real, portanto índice próximo de 0.
        # ----------------------------------------------------------------
        norm_calib  = max(0.0, 1.0 - calib_error / 0.20)   # peso 40%
        norm_r2     = max(0.0, r2)                           # peso 40%
        norm_rmse   = max(0.0, 1.0 - min(rmse / 50.0, 1.0)) # peso 20%
        hallucination_index = (0.40 * norm_calib + 0.40 * norm_r2 + 0.20 * norm_rmse)

        return ModelMetrics(
            mae=round(mae, 3),
            rmse=round(rmse, 3),
            r2=round(r2, 4),
            coverage_80=round(cov_80, 4),
            coverage_90=round(cov_90, 4),
            coverage_95=round(cov_95, 4),
            sharpness=round(sharpness, 2),
            calibration_error=round(calib_error, 4),
            hallucination_index=round(hallucination_index, 4),
        )

    # ------------------------------------------------------------------
    def get_feature_importance(self) -> pd.DataFrame:
        """Retorna importância de cada feature (coeficiente bayesiano)."""
        if not self.is_trained:
            raise RuntimeError("Modelo não treinado.")
        return pd.DataFrame({
            "feature":     self.feature_names,
            "coeficiente": self.model.coef_.round(4),
            "importancia": np.abs(self.model.coef_).round(4),
        }).sort_values("importancia", ascending=False)


# =============================================================================
# EXECUÇÃO RÁPIDA PARA VERIFICAÇÃO
# =============================================================================
if __name__ == "__main__":
    from data_generator import generate_climate_energy_data

    print("Gerando dados...")
    df = generate_climate_energy_data(n_hours=2160)

    print("Treinando modelo...")
    modelo = EnergyForecastModel()
    metricas = modelo.fit(df)

    print("\n📊 MÉTRICAS DO MODELO")
    print(f"  MAE  : {metricas.mae:.3f} kWh")
    print(f"  RMSE : {metricas.rmse:.3f} kWh")
    print(f"  R²   : {metricas.r2:.4f}")
    print(f"  Cobertura IC 80%: {metricas.coverage_80:.1%}")
    print(f"  Cobertura IC 90%: {metricas.coverage_90:.1%}")
    print(f"  Cobertura IC 95%: {metricas.coverage_95:.1%}")
    print(f"  Sharpness (IC95 width): {metricas.sharpness:.2f} kWh")
    print(f"  Erro de Calibração: {metricas.calibration_error:.4f}")
    print(f"  🛡️ Índice Anti-Alucinação: {metricas.hallucination_index:.4f}")

    print("\n🔍 IMPORTÂNCIA DAS FEATURES")
    print(modelo.get_feature_importance().to_string(index=False))
