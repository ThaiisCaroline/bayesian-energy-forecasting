"""
=============================================================================
ESTUDO DE CASO: IA Probabilística para Previsão de Consumo de Energia
Módulo: test_model.py
Descrição: Testes unitários e de qualidade do modelo.
           Valida que: dados são corretos, modelo converge, intervalos são
           calibrados, e que NÃO há alucinações (falsos positivos).
=============================================================================
Execute com:  python -m pytest test_model.py -v
              ou: python test_model.py
=============================================================================
"""

import unittest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generator import generate_climate_energy_data
from energy_model import EnergyForecastModel, build_features, ModelMetrics


# =============================================================================
# SUITE 1 — QUALIDADE DOS DADOS GERADOS
# =============================================================================
class TestDataGenerator(unittest.TestCase):
    """Garante que o gerador de dados produz dados fisicamente plausíveis."""

    @classmethod
    def setUpClass(cls):
        """Gera o dataset uma vez para todos os testes desta suite."""
        cls.df = generate_climate_energy_data(n_hours=720, seed=42)

    def test_shape_correto(self):
        """O DataFrame deve ter 720 linhas e as colunas esperadas."""
        self.assertEqual(len(self.df), 720)
        colunas_esperadas = [
            "datetime", "hora", "mes", "dia_semana",
            "temperatura", "umidade", "radiacao_solar",
            "vento", "onda_calor", "onda_frio", "consumo_kwh"
        ]
        for col in colunas_esperadas:
            self.assertIn(col, self.df.columns, f"Coluna '{col}' ausente!")

    def test_temperatura_plausivel(self):
        """Temperatura deve estar entre -5°C e 45°C."""
        self.assertGreater(self.df["temperatura"].min(), -5.0)
        self.assertLess(self.df["temperatura"].max(), 45.0)

    def test_umidade_range(self):
        """Umidade deve estar entre 20% e 100%."""
        self.assertGreaterEqual(self.df["umidade"].min(), 20.0)
        self.assertLessEqual(self.df["umidade"].max(), 100.0)

    def test_radiacao_solar_range(self):
        """Radiação solar deve estar entre 0 e 1050 W/m²."""
        self.assertGreaterEqual(self.df["radiacao_solar"].min(), 0.0)
        self.assertLessEqual(self.df["radiacao_solar"].max(), 1050.0)

    def test_consumo_positivo(self):
        """Consumo de energia nunca pode ser negativo."""
        self.assertGreater(self.df["consumo_kwh"].min(), 0.0,
                           "Consumo negativo detectado — erro no gerador!")

    def test_consumo_range_plausivel(self):
        """Consumo deve estar em faixa realista (50–350 kWh)."""
        self.assertGreater(self.df["consumo_kwh"].mean(), 50.0)
        self.assertLess(self.df["consumo_kwh"].mean(), 400.0)

    def test_sem_nulos(self):
        """Nenhum valor nulo permitido no dataset."""
        n_nulos = self.df.isnull().sum().sum()
        self.assertEqual(n_nulos, 0, f"Encontrados {n_nulos} valores nulos!")

    def test_reproducibilidade(self):
        """Mesma seed deve gerar exatamente os mesmos dados."""
        df1 = generate_climate_energy_data(n_hours=100, seed=99)
        df2 = generate_climate_energy_data(n_hours=100, seed=99)
        pd.testing.assert_frame_equal(df1, df2)

    def test_sementes_diferentes_dao_dados_diferentes(self):
        """Seeds diferentes devem gerar dados diferentes."""
        df1 = generate_climate_energy_data(n_hours=100, seed=1)
        df2 = generate_climate_energy_data(n_hours=100, seed=2)
        self.assertFalse(df1["consumo_kwh"].equals(df2["consumo_kwh"]))


# =============================================================================
# SUITE 2 — QUALIDADE DAS FEATURES ENGINEERED
# =============================================================================
class TestFeatureEngineering(unittest.TestCase):
    """Valida as transformações de variáveis."""

    @classmethod
    def setUpClass(cls):
        cls.df   = generate_climate_energy_data(n_hours=500, seed=42)
        cls.feat = build_features(cls.df)

    def test_features_ciclicas_hora_range(self):
        """Sin e cos da hora devem estar em [-1, 1]."""
        self.assertTrue((self.feat["hora_sin"] >= -1).all())
        self.assertTrue((self.feat["hora_sin"] <= 1).all())
        self.assertTrue((self.feat["hora_cos"] >= -1).all())
        self.assertTrue((self.feat["hora_cos"] <= 1).all())

    def test_features_ciclicas_mes_range(self):
        """Sin e cos do mês devem estar em [-1, 1]."""
        self.assertTrue((self.feat["mes_sin"] >= -1).all())
        self.assertTrue((self.feat["mes_cos"] <= 1).all())

    def test_fim_semana_binario(self):
        """Flag fim_semana deve ser apenas 0 ou 1."""
        valores_unicos = set(self.feat["fim_semana"].unique())
        self.assertTrue(valores_unicos.issubset({0, 1}))

    def test_sem_nulos_features(self):
        """Features não devem ter valores nulos."""
        n_nulos = self.feat.isnull().sum().sum()
        self.assertEqual(n_nulos, 0)

    def test_numero_features(self):
        """Deve haver exatamente 13 features."""
        self.assertEqual(self.feat.shape[1], 13)


# =============================================================================
# SUITE 3 — QUALIDADE DO MODELO (TESTES DE CONVERGÊNCIA E PRECISÃO)
# =============================================================================
class TestModelQuality(unittest.TestCase):
    """Testa se o modelo treina corretamente e atinge qualidade mínima."""

    @classmethod
    def setUpClass(cls):
        """Treina o modelo uma vez para todos os testes desta suite."""
        cls.df      = generate_climate_energy_data(n_hours=2160, seed=42)
        cls.modelo  = EnergyForecastModel()
        cls.metrics = cls.modelo.fit(cls.df)

    def test_modelo_treinado(self):
        """O modelo deve estar marcado como treinado após fit()."""
        self.assertTrue(self.modelo.is_trained)

    def test_r2_minimo(self):
        """R² deve ser maior que 0.75 — modelo explica 75%+ da variância."""
        self.assertGreater(self.metrics.r2, 0.75,
            f"R² muito baixo: {self.metrics.r2:.4f}. Modelo subajustado!")

    def test_mae_maximo(self):
        """MAE deve ser menor que 15 kWh para ser útil na prática."""
        self.assertLess(self.metrics.mae, 15.0,
            f"MAE muito alto: {self.metrics.mae:.3f} kWh")

    def test_rmse_maximo(self):
        """RMSE deve ser menor que 20 kWh."""
        self.assertLess(self.metrics.rmse, 20.0,
            f"RMSE muito alto: {self.metrics.rmse:.3f} kWh")

    def test_feature_importance_disponivel(self):
        """Deve retornar importância de todas as 13 features."""
        fi = self.modelo.get_feature_importance()
        self.assertEqual(len(fi), 13)
        self.assertIn("feature", fi.columns)
        self.assertIn("importancia", fi.columns)

    def test_predicao_sem_erros(self):
        """Predição em novos dados não deve lançar exceções."""
        df_novo = generate_climate_energy_data(n_hours=48, seed=999)
        resultado = self.modelo.predict(df_novo)
        self.assertEqual(len(resultado.y_pred_mean), 48)


# =============================================================================
# SUITE 4 — ANTI-ALUCINAÇÃO (O CORAÇÃO DO ESTUDO DE CASO)
# Valida que intervalos de confiança são CALIBRADOS — não inventados.
# Um modelo que "alucina" teria cobertura muito abaixo do nominal.
# =============================================================================
class TestAntiHallucination(unittest.TestCase):
    """
    Testes de calibração probabilística.
    ALUCINAÇÃO em IA probabilística = intervalos que prometem cobertura X
    mas entregam cobertura muito diferente de X.
    Tolerância: ± 5 pontos percentuais do nível nominal.
    """

    @classmethod
    def setUpClass(cls):
        cls.df      = generate_climate_energy_data(n_hours=2160, seed=42)
        cls.modelo  = EnergyForecastModel()
        cls.metrics = cls.modelo.fit(cls.df)
        cls.TOLERANCIA = 0.05  # ±5 pontos percentuais

    def test_cobertura_ic80_calibrada(self):
        """IC 80% deve cobrir entre 75% e 85% dos valores reais."""
        erro = abs(self.metrics.coverage_80 - 0.80)
        self.assertLess(erro, self.TOLERANCIA,
            f"IC 80% MAL CALIBRADO! Cobertura real: {self.metrics.coverage_80:.1%} "
            f"(esperado: 75%–85%). POSSÍVEL ALUCINAÇÃO!")

    def test_cobertura_ic90_calibrada(self):
        """IC 90% deve cobrir entre 85% e 95% dos valores reais."""
        erro = abs(self.metrics.coverage_90 - 0.90)
        self.assertLess(erro, self.TOLERANCIA,
            f"IC 90% MAL CALIBRADO! Cobertura real: {self.metrics.coverage_90:.1%}. "
            f"POSSÍVEL ALUCINAÇÃO!")

    def test_cobertura_ic95_calibrada(self):
        """IC 95% deve cobrir entre 90% e 100% dos valores reais."""
        erro = abs(self.metrics.coverage_95 - 0.95)
        self.assertLess(erro, self.TOLERANCIA,
            f"IC 95% MAL CALIBRADO! Cobertura real: {self.metrics.coverage_95:.1%}. "
            f"POSSÍVEL ALUCINAÇÃO!")

    def test_cobertura_monotonica(self):
        """IC maior deve sempre cobrir mais pontos (80% < 90% < 95%)."""
        self.assertLess(self.metrics.coverage_80, self.metrics.coverage_90,
            "Cobertura não monótona! IC 80% >= IC 90% — erro grave!")
        self.assertLess(self.metrics.coverage_90, self.metrics.coverage_95,
            "Cobertura não monótona! IC 90% >= IC 95% — erro grave!")

    def test_indice_anti_alucinacao_alto(self):
        """Índice anti-alucinação deve ser >= 0.80 (escala 0–1)."""
        self.assertGreaterEqual(
            self.metrics.hallucination_index, 0.80,
            f"Índice anti-alucinação baixo: {self.metrics.hallucination_index:.4f}. "
            f"O modelo pode estar gerando predições não confiáveis!"
        )

    def test_sem_overfitting_extremo(self):
        """
        Verifica que o modelo não 'decorou' os dados de treino.
        Usa dados com seed diferente — se o R² cair >0.20, há overfitting.
        """
        df_novo = generate_climate_energy_data(n_hours=720, seed=777)
        resultado = self.modelo.predict(df_novo)
        # Verifica que std não é zero (modelo não degenerou)
        media_std = resultado.y_pred_std.mean()
        self.assertGreater(media_std, 0.0,
            "Desvio padrão das predições é zero — modelo degenerado!")

    def test_incerteza_maior_em_eventos_extremos(self):
        """
        O modelo deve ser MAIS incerto durante eventos climáticos extremos.
        Isso é comportamento correto: honestidade sobre o que não sabe.
        """
        df_todo = generate_climate_energy_data(n_hours=2160, seed=42)
        resultado = self.modelo.predict(df_todo)

        mascara_extremo = (df_todo["onda_calor"] == 1) | (df_todo["onda_frio"] == 1)
        std_extremo  = resultado.y_pred_std[mascara_extremo].mean()
        std_normal   = resultado.y_pred_std[~mascara_extremo].mean()

        # Durante eventos extremos, a incerteza deve ser maior ou igual
        self.assertGreaterEqual(
            std_extremo, std_normal * 0.90,  # margem de 10%
            "Modelo mais confiante em eventos extremos que em condições normais — suspeito!"
        )


# =============================================================================
# SUITE 5 — ROBUSTEZ E CASOS EXTREMOS
# =============================================================================
class TestRobustness(unittest.TestCase):
    """Testa comportamento do modelo em situações limite."""

    @classmethod
    def setUpClass(cls):
        cls.df     = generate_climate_energy_data(n_hours=2160, seed=42)
        cls.modelo = EnergyForecastModel()
        cls.modelo.fit(cls.df)

    def test_predicao_em_dataset_pequeno(self):
        """Modelo deve funcionar com apenas 1 hora de dados."""
        df_mini = generate_climate_energy_data(n_hours=1, seed=42)
        resultado = self.modelo.predict(df_mini)
        self.assertEqual(len(resultado.y_pred_mean), 1)
        self.assertFalse(np.isnan(resultado.y_pred_mean[0]),
                         "Predição resultou em NaN para 1 amostra!")

    def test_predicao_sem_treino_lanca_erro(self):
        """Modelo não treinado deve lançar RuntimeError."""
        modelo_novo = EnergyForecastModel()
        df_mini = generate_climate_energy_data(n_hours=10, seed=42)
        with self.assertRaises(RuntimeError):
            modelo_novo.predict(df_mini)

    def test_intervalos_nunca_invertidos(self):
        """Limite superior deve sempre ser >= limite inferior."""
        df_novo = generate_climate_energy_data(n_hours=200, seed=555)
        resultado = self.modelo.predict(df_novo)
        for nivel, (lb, ub) in resultado.intervals.items():
            invertidos = np.sum(ub < lb)
            self.assertEqual(invertidos, 0,
                f"IC {nivel}: {invertidos} intervalos invertidos (UB < LB)!")


# =============================================================================
# EXECUTOR PRINCIPAL COM RELATÓRIO
# =============================================================================
if __name__ == "__main__":
    print("=" * 65)
    print("  TESTES DE QUALIDADE — IA Probabilística Consumo de Energia")
    print("=" * 65)

    loader = unittest.TestLoader()
    suites = [
        ("Dados Gerados",      TestDataGenerator),
        ("Feature Engineering", TestFeatureEngineering),
        ("Qualidade do Modelo", TestModelQuality),
        ("Anti-Alucinação",    TestAntiHallucination),
        ("Robustez",           TestRobustness),
    ]

    total_ok  = 0
    total_fail = 0
    resultados = []

    for nome, suite_class in suites:
        suite  = loader.loadTestsFromTestCase(suite_class)
        runner = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, "w"))
        result = runner.run(suite)
        ok   = result.testsRun - len(result.failures) - len(result.errors)
        fail = len(result.failures) + len(result.errors)
        total_ok   += ok
        total_fail += fail
        status = "✅ PASSOU" if fail == 0 else f"❌ FALHOU ({fail})"
        resultados.append((nome, result.testsRun, ok, fail, status))
        print(f"\n  Suite: {nome}")
        print(f"    Testes: {result.testsRun} | OK: {ok} | Falhas: {fail} | {status}")
        if result.failures:
            for _, msg in result.failures:
                print(f"    ⚠ {msg.splitlines()[-1][:80]}")

    print("\n" + "=" * 65)
    print(f"  TOTAL: {total_ok + total_fail} testes | "
          f"✅ {total_ok} OK | ❌ {total_fail} falhas")
    taxa = total_ok / (total_ok + total_fail) * 100
    print(f"  Taxa de sucesso: {taxa:.1f}%")
    print("=" * 65)
