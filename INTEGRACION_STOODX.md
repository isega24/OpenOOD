# Integración STOOD-X en OpenOOD

## Resumen de la Integración

La metodología **STOOD-X** (Statistical Test for Out-Of-Distribution with Explainability) ha sido integrada en el repositorio OpenOOD para proporcionar detección OOD con explicabilidad mediante tests estadísticos no paramétricos.

## Archivos Integrados

### Core de STOOD-X
- `openood/postprocessors/stoodx_postprocessor.py` - Postprocesador principal
- `openood/postprocessors/stoodx_core.py` - Implementación del algoritmo STOOD-X
- `openood/postprocessors/stoodx_features.py` - Utilidades de extracción de características
- `openood/postprocessors/STOODX.py` - Clase principal del detector (desde S-STOOD-X)
- `openood/postprocessors/STOODXPostprocessor.py` - Postprocesador original (backup)
- `openood/postprocessors/featureStractor.py` - Extractor de características
- `openood/postprocessors/featureVisualization.py` - Visualización y explicabilidad

### Documentación
- `openood/postprocessors/README_STOODX.md` - Guía completa de uso
- `openood/examples/stoodx_example.py` - Script de ejemplo

### Configuración
- `openood/postprocessors/__init__.py` - Registro del postprocesador

## Características Principales

### 1. Detección Estadística No Paramétrica
- Usa el test **Wilcoxon-Mann-Whitney** para comparar distancias en el espacio de características
- Sin asunciones paramétricas (no asume distribución Gaussiana)
- Escalable a datasets grandes y características de alta dimensión

### 2. Explicabilidad Integrada
- Genera explicaciones visuales basadas en conceptos
- Alineado con el paradigma BLUE XAI (Responsable, Legal, Confiable, Ético)
- Muestra vecinos más cercanos e importancia de características

### 3. Compatible con Múltiples Arquitecturas
- CNNs (ResNet, DenseNet, etc.)
- Transformers (ViT, etc.)
- Funciona como post-hoc (no requiere reentrenamiento)

## Uso Básico

```python
from openood.postprocessors import STOODXPostprocessor

# Configurar
config.postprocessor = dict(
    name='stoodx',
    k_neighbors=500,
    k_NNs=50,
    quantile=0.99,
    feature_name='layer4',
    intraclass=True,
)

# Ejecutar
python main.py configs/cifar10/resnet18/stoodx.py
```

## Rendimiento

| Dataset | Arquitectura | Near-OOD AUROC | Far-OOD AUROC |
|---------|-------------|----------------|---------------|
| CIFAR-10 | ResNet18 | 89.53% | 92.01% |
| ImageNet-1K | ViT-B/16 | 81.95% | 92.20% |

## Referencia

**Paper:** STOOD-X: Explainable out-of-distribution detection via nonparametric statistical testing on large-scale datasets  
**Autores:** Iván Sevillano-García, Julián Luengo, Francisco Herrera  
**Publicación:** Pattern Recognition, Vol. 177, 2026  
**DOI:** [10.1016/j.patcog.2026.113254](https://doi.org/10.1016/j.patcog.2026.113254)  
**arXiv:** [2504.02685](https://arxiv.org/abs/2504.02685)

## Repositorios

- **OpenOOD:** https://github.com/Jingkang50/OpenOOD
- **S-STOOD-X:** https://github.com/ari-dasci/S-STOOD-X

## Estado de la Integración

✅ Postprocesador integrado y registrado  
✅ Documentación completa añadida  
✅ Script de ejemplo creado  
✅ Caché de características implementado  
✅ Compatible con evaluación API de OpenOOD  

## Próximos Pasos Sugeridos

1. **Tests de validación:** Ejecutar benchmarks en CIFAR-10/100 para verificar rendimiento
2. **Configuraciones predefinidas:** Añadir configs para datasets comunes
3. **Documentación adicional:** Tutoriales paso a paso en el README principal
4. **CI/CD:** Añadir tests automáticos para el postprocesador

---

*Integración realizada el 22 de abril de 2026*
