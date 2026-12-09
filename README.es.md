> 🇺🇸 [Read in English](README.md) | 🇪🇸 **Español**

# 🎓 Start Your Quant - Primeros Pasos en Trading Cuantitativo

**De cero a quant trader profesional con módulos prácticos y progresivos.**

Aprende trading cuantitativo de forma estructurada, a tu propio ritmo, con ejemplos reales y ejercicios hands-on. Desde conceptos básicos hasta estrategias institucionales.

> 🌟 **Completamente gratis y open source** - Disponible como [GitHub Pages](https://jefrnc.github.io/start-your-quant)

---

## ⚠️ Disclaimer

Este repositorio refleja mi camino personal aprendiendo trading cuantitativo. Las ideas y conceptos vienen de **mi experiencia estudiando cursos, asistiendo a seminarios y charlas, leyendo libros, y practicando en los mercados**. Para varios temas académicos y técnicos, usé herramientas de IA (Perplexity, Claude, ChatGPT) para ayudarme a desarrollar y articular mis ideas de manera más completa — pero las ideas centrales, la estructura y la perspectiva de trading son mías.

Es un punto de partida, no una verdad absoluta.

Si encontrás alguna **mejora, corrección o ampliación** de algún tema, **no dudes en enviar un pull request**. Cuestioná el contenido — la idea es que esto sea útil como base y que crezca con los aportes de la comunidad.

Si este repo te sirvió y pensás que tu comentario, observación o aporte me podría ayudar a mí o a otros, **mandalo sin dudar**. Estaría más que agradecido.

---

## 🚀 ¿Por dónde empiezo?

| Tu Nivel | Empieza Aquí | Tiempo |
|----------|--------------|--------|
| **Total principiante** | [🎯 ¿Qué es ser Quant?](learning-path/fundamentos/f1-que-es-ser-quant/) | 2-4 meses |
| **Sé algo de Python** | [🐍 Python Trading Básico](learning-path/fundamentos/f2-python-trading-basico/) | 1-3 meses |
| **Ya tradeo manualmente** | [📊 Indicadores Técnicos](learning-path/fundamentos/f3-indicadores-tecnicos/) | 1-2 meses |
| **Quiero mi primera estrategia** | [🤖 Primera Estrategia](learning-path/fundamentos/f4-primera-estrategia/) | Inmediato |
| **Desarrollador avanzado** | [🏗️ Infraestructura](infrastructure/) | Inmediato |

**¿No sabes por dónde empezar?** → [📖 Guía de Inicio](GETTING-STARTED.md) | [📚 Ruta de Aprendizaje](learning-path/)

---

## 📚 Índice del Contenido

### Conceptos Fundamentales

- [Introducción](core-concepts/Introduction.md) - Qué es el trading cuantitativo y por qué funciona
- [Gestión de Riesgo](core-concepts/Risk-Management.md) - Frameworks sistemáticos de control de riesgo
- [Métricas de Performance](core-concepts/Performance-Metrics.md) - Métricas clave para evaluación de estrategias
- [Instrumentos Financieros](core-concepts/Financial-Instruments.md) - Tipos de instrumentos y sus características
- [Historia del Algo Trading](core-concepts/History-of-Algo-Trading.md) - Evolución del trading algorítmico
- [Sesgos Cognitivos en Algo Trading](core-concepts/Cognitive-Biases-Algo-Trading.md) - Cómo los sesgos afectan tus decisiones
- [Crecimiento Compuesto y Riesgo](core-concepts/Compound-Growth-and-Risk.md) - Matemáticas del crecimiento sostenible
- [Métricas de Crecimiento Esperado](core-concepts/Expected-Growth-Metrics-Hierarchy.md) - Jerarquía de métricas de rendimiento
- [Framework de Plan de Trading](core-concepts/Trading-Plan-Framework.md) - Cómo estructurar tu plan de trading
- [Anatomía de Sistemas de Trading](core-concepts/Trading-Systems-Anatomy.md) - Componentes de un sistema de trading

### Prácticas Técnicas

- [Desarrollo de Estrategias](technical-practices/Strategy-Development.md) - Enfoque sistemático para creación de estrategias
- [Backtesting - Tres Niveles](technical-practices/Backtesting-Three-Levels.md) - Metodologías de backtesting por nivel de complejidad
- [Errores Comunes de Backtesting](technical-practices/Backtesting-Common-Errors.md) - Trampas frecuentes y cómo evitarlas
- [Calidad de Datos y Ajustes](technical-practices/Data-Quality-Adjustments.md) - Limpieza y preparación de datos financieros
- [Filtros y Selección de Activos](technical-practices/Filters-Asset-Selection-Examples.md) - Ejemplos prácticos de filtrado
- [Principios de Diseño KISS](technical-practices/KISS-Design-Principles.md) - Mantener las estrategias simples y efectivas
- [Método Científico en Trading](technical-practices/Scientific-Method-System-Development.md) - Aplicar el método científico al desarrollo de sistemas
- [Estructura de Entradas y Salidas](technical-practices/System-Structure-Entries-Exits.md) - Diseño de reglas de entrada y salida

### Temas Avanzados

- [Datos Alternativos](advanced-topics/Alternative-Data.md) - Fuentes de datos no tradicionales
- [Optimización de Portafolios](advanced-topics/Portfolio-Optimization.md) - Aplicación de teoría moderna de portafolios
- [Position Sizing Dinámico](advanced-topics/Dynamic-Position-Sizing.md) - Ajuste dinámico del tamaño de posición
- [Algoritmos de Ejecución](advanced-topics/Execution-Algorithms.md) - Optimización de ejecución de órdenes
- [Detección de Regímenes](advanced-topics/Regime-Detection.md) - Identificar cambios de régimen en el mercado

### Documentación Detallada (docs/)

| Categoría | Contenido |
|-----------|-----------|
| [Fundamentos](docs/fundamentals/) | Qué es quant, tipos de estrategias, discrecional vs cuantitativo |
| [Setup](docs/setup/) | Configuración de brokers, data providers, getting started |
| [Estrategias](docs/strategies/) | Gap & Go, VWAP Reclaim, Low Float Runners, First Green/Red Day, Short Selling |
| [Indicadores](docs/indicators/) | Moving Averages, VWAP, Bollinger Bands, Parabolic SAR, Gap/Float, Volumen |
| [Backtesting](docs/backtesting/) | Motor simple, métricas, overfitting, walk-forward analysis |
| [Riesgo](docs/risk/) | Position sizing, stops, portfolio risk, riesgo asimétrico |
| [Datos](docs/data/) | Fuentes de datos, limpieza, datos real-time, datasets de backtesting |
| [Análisis](docs/analysis/) | ML, sentimiento, microestructura, análisis fundamental, transformers |
| [Automatización](docs/automation/) | Arquitectura de sistemas, robo-advisors, estrategias de automatización |
| [Herramientas](docs/tools/) | Librerías esenciales, infraestructura avanzada, deployment en producción |
| [Compliance](docs/compliance/) | Frameworks regulatorios, AI ético en trading |
| [Validación](docs/validation/) | Testing de estrategias, evaluación de modelos, consideraciones institucionales |
| [Referencia Rápida](docs/QUICK_REFERENCE.md) | Cheat sheet de conceptos clave |

### Templates y Scripts

- [Templates de Estrategias](templates/strategies/) - Frameworks listos para usar (momentum, mean-reversion)
- [Calculadoras de Métricas](scripts/strategy-metrics/) - Sharpe ratio, max drawdown, profit factor

### Ejemplos del Mundo Real

- [IBKR Premarket Trader](examples/ibkr-premarket-trader/) - Sistema de gap trading para small caps

### Infraestructura

- [Stack de Trading](infrastructure/) - Docker, Kubernetes, monitoreo, data pipelines

### Código Fuente de Referencia (src/)

```
src/
├── indicators/       # MovingAverages (SMA/EMA/WMA), VWAP con bandas
├── strategies/       # Gap and Go strategy
├── backtesting/      # Motor simple + export CSV (TraderVue/TradesViz)
├── risk/             # Position sizing (fixed, Kelly, ATR, risk parity)
├── data/             # Interfaces de datos (yfinance, Alpha Vantage)
└── examples/         # Ejemplo integrado completo
```

## 🛠️ Quick Start para Desarrolladores

```bash
# Clonar el repositorio
git clone https://github.com/jefrnc/start-your-quant.git
cd start-your-quant

# Instalar dependencias mínimas para los ejemplos de src/ y los scripts de métricas
pip install pandas numpy matplotlib seaborn requests

# Ejecutar el ejemplo integrado (precios simulados, misma salida en cada corrida)
python src/examples/complete_strategy_example.py

# Calculadoras de métricas, sobre los trades de ejemplo incluidos (datos sintéticos)
python scripts/strategy-metrics/sharpe-calculator/calculate_sharpe.py --trades scripts/strategy-metrics/sample_trades.csv
python scripts/strategy-metrics/max-drawdown/calculate_drawdown.py --trades scripts/strategy-metrics/sample_trades.csv
python scripts/strategy-metrics/profit-factor/calculate_profit_factor.py --trades scripts/strategy-metrics/sample_trades.csv
```

### Vista previa local del sitio (Jekyll)

```bash
bundle install
bundle exec jekyll serve
# Sitio en http://localhost:4000/start-your-quant/
```

## 🛠️ Stack Tecnológico

- **Python** como lenguaje principal
- **Pandas/NumPy** para manipulación de datos
- **Plotly/Matplotlib** para visualización
- **yfinance/Polygon** para datos de mercado
- **IBKR TWS** para ejecución
- **Jekyll** para el sitio en GitHub Pages
- **Docker/Kubernetes** para infraestructura

## 🤝 Contribuciones

Cualquier mejora, corrección u observación es enormemente agradecida:

- 🐛 **Reportá errores** en implementaciones o documentación
- 💡 **Sugerí mejoras** en estrategias o metodologías
- 📚 **Proponé nuevo contenido** basado en tu experiencia
- 🔧 **Optimizá código** existente o agregá nuevas funcionalidades

**¿Cómo contribuir?** Abrí un issue o mandá un pull request directamente.

## 📚 Recursos Adicionales Recomendados

### Cursos y Material Educativo

- **[Trading Cuantitativo en Python](https://github.com/AxelMunguiaQuintero/Trading-Cuantitativo-en-Python)** - Curso completo con 15+ módulos prácticos (integración con brokers, ML aplicado, análisis de sentimiento). Material que inspiró varias implementaciones de este repositorio.

### Herramientas y Plataformas

- **[QuantConnect](https://www.quantconnect.com/)** - Backtesting en la nube con datos institucionales
- **[Backtrader](https://github.com/mementum/backtrader)** - Framework de backtesting en Python
- **[TradingView](https://www.tradingview.com/)** - Análisis técnico y alertas

### Libros Fundamentales

- **"Quantitative Trading"** - Ernest Chan
- **"Algorithmic Trading"** - Ernie Chan
- **"A Man for All Markets"** - Edward Thorp

### Comunidades

- **[QuantStart](https://www.quantstart.com/)** - Artículos técnicos de trading cuantitativo
- **[r/algotrading](https://reddit.com/r/algotrading)** - Comunidad activa de traders algorítmicos

### APIs y Proveedores de Datos

- **[Alpha Vantage](https://www.alphavantage.co/)** - API gratuita
- **[Polygon.io](https://polygon.io/)** - Datos en tiempo real e históricos

---

> **⚠️ Disclaimer de riesgo:** Este contenido es puramente educativo. El trading implica riesgo de pérdida. Siempre operá con gestión de riesgo adecuada.
