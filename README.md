# ⚡ ML Volatilidad — Feature Engineering H1 sobre Ticks EUR/USD

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#)
[![Market](https://img.shields.io/badge/Market-Forex%20EUR%2FUSD-purple.svg)](#)

## 📌 Visión General

Módulo de procesamiento de datos financieros de alta frecuencia en **Python** que transforma datos tick-by-tick de **EUR/USD** en barras horarias (**H1**) enriquecidas con variables de volatilidad y microestructura (`eurusd_h1_features.csv`) para modelos de Machine Learning.

---

## 📁 Estructura del Proyecto

- `01_resample_ticks_to_h1.py` — Script de remuestreo (resampling) de ticks a velas H1 y extracción de features de volatilidad.
- `eurusd_h1_features.csv` — Dataset resultante con características horarias listas para modelado.
