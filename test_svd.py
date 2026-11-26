"""Pruebas simples: ejecutar con python test_svd.py."""

import tempfile
from pathlib import Path

import numpy as np

from svd_motor import (
    ESTRATEGIAS,
    borrar_experimentos,
    consultar_experimentos,
    curva_energia,
    descomponer,
    descomponer_imagen,
    energia,
    guardar_experimentos,
    k_objetivo,
    metricas,
    reconstruir,
    valores_completos,
)


def probar_rango_completo():
    generador = np.random.default_rng(12)
    for forma in [(13, 9), (9, 13), (13, 9, 3)]:
        original = generador.uniform(10, 245, forma)
        rango = min(forma[:2])
        for estrategia in ESTRATEGIAS:
            factores = descomponer_imagen(original, estrategia, rango)
            assert all(U.shape[1] == Vt.shape[0] == rango for U, _, Vt in factores), estrategia
            recuperada = reconstruir(factores, rango)
            assert recuperada.shape == original.shape
            assert np.allclose(recuperada, original, atol=1e-8), estrategia
            assert metricas(original, recuperada)["mse"] < 1e-16


def probar_energia():
    original = np.random.default_rng(3).uniform(0, 255, (15, 11, 3))
    valores = valores_completos(original)
    rango = min(original.shape[:2])
    for cuadrada in [False, True]:
        curva = curva_energia(valores, cuadrada)
        assert curva.shape == (3, rango)
        assert np.all(np.diff(curva, axis=1) >= -1e-14)
        assert np.allclose(curva[:, -1], 1.0)
        assert np.allclose(energia(valores, rango, cuadrada), 1.0)
        objetivo = 95
        k = k_objetivo(valores, objetivo, cuadrada)
        assert np.all(energia(valores, k, cuadrada) >= objetivo / 100 - 1e-14)
        if k > 1:
            assert np.any(energia(valores, k - 1, cuadrada) < objetivo / 100)


def probar_aleatorizada():
    generador = np.random.default_rng(42)
    izquierda, _ = np.linalg.qr(generador.normal(size=(60, 45)))
    derecha, _ = np.linalg.qr(generador.normal(size=(45, 45)))
    matriz = (izquierda * np.geomspace(100, 0.01, 45)) @ derecha.T
    errores = []
    for estrategia in ["Truncada", "Aleatorizada (HPC)"]:
        u, s, vt = descomponer(matriz, estrategia, 8, p=10, q=2, semilla=42)
        aproximacion = (u[:, :8] * s[:8]) @ vt[:8]
        errores.append(np.linalg.norm(matriz - aproximacion, "fro"))
    assert errores[1] <= errores[0] * 1.10 + 1e-9, errores


def exigir_error(funcion):
    try:
        funcion()
    except ValueError:
        return
    raise AssertionError("Se esperaba ValueError para un k inválido")


def probar_k_invalido():
    matriz = np.ones((8, 6))
    factores = descomponer_imagen(matriz, "Delgada", 3)
    for k in [0, -1, 7]:
        exigir_error(lambda: reconstruir(factores, k))
        for estrategia in ESTRATEGIAS:
            exigir_error(lambda: descomponer(matriz, estrategia, k))


def probar_sqlite():
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = str(Path(carpeta) / "pruebas.db")
        fila = {"imagen": "fruta.png", "m": 8, "n": 6,
                "estrategia": "Delgada", "k": 3, "p": 10, "q": 2,
                "hilos": 1, "cpu": 0.01, "real": 0.02,
                "energia": 0.95, "mse": 1.25}
        guardar_experimentos([fila], ruta=ruta)
        filas = consultar_experimentos(ruta=ruta)
        assert len(filas) == 1
        assert filas[0]["imagen"] == "fruta.png"
        assert filas[0]["k"] == 3
        assert np.isclose(filas[0]["mse"], 1.25)
        assert filas[0]["fecha"]
        borrar_experimentos(ids=[filas[0]["id"]], ruta=ruta)
        assert consultar_experimentos(ruta=ruta) == []
        guardar_experimentos([fila, fila], ruta=ruta)
        borrar_experimentos(ruta=ruta)
        assert consultar_experimentos(ruta=ruta) == []


if __name__ == "__main__":
    probar_rango_completo()
    probar_energia()
    probar_aleatorizada()
    probar_k_invalido()
    probar_sqlite()
    print("Todas las pruebas SVD pasaron.")
