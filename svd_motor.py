"""SVD, mediciones y almacenamiento, sin interfaz gráfica."""

from contextlib import closing
from datetime import datetime
from io import BytesIO
import sqlite3
import time
import warnings

import numpy as np
from scipy.sparse.linalg import svds
from threadpoolctl import threadpool_limits

ESTRATEGIAS = ['Tradicional', 'Delgada', 'Truncada', 'Aleatorizada (HPC)']


def validar_k(k, rango):
    if not isinstance(k, (int, np.integer)) or not 0 < k <= rango:
        raise ValueError(f'k debe ser entero entre 1 y {rango}.')


def canales(A):
    A = np.asarray(A, dtype=np.float64)
    if A.ndim == 2:
        return [A]
    if A.ndim == 3 and A.shape[2] == 3:
        return [A[:, :, c] for c in range(3)]
    raise ValueError('Se requiere una matriz gris o una imagen RGB.')


def descomponer(A, estrategia, k, p=10, q=2, semilla=0):
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or not A.size or not np.isfinite(A).all():
        raise ValueError('La matriz debe ser bidimensional, finita y no vacía.')
    rango = min(A.shape)
    validar_k(k, rango)
    if p < 0 or q < 0 or int(p) != p or int(q) != q:
        raise ValueError('p y q deben ser enteros no negativos.')
    if estrategia == 'Truncada' and k == rango:
        warnings.warn('Truncada: k alcanza el rango; se usa Delgada.', stacklevel=2)
    return recortar(svd_canal(A, estrategia, k, p, q, semilla))


def recortar(factores):
    """Recorta U y Vt al rango y libera las matrices completas de Tradicional."""
    U, S, Vt = factores
    r = len(S)
    if U.shape[1] > r or Vt.shape[0] > r:
        return U[:, :r].copy(), S, Vt[:r, :].copy()
    return U, S, Vt


def svd_canal(A, estrategia, k, p, q, semilla):
    """Cálculo puro; la validación se hace antes de medir."""
    rango = min(A.shape)
    if estrategia == 'Tradicional':
        return np.linalg.svd(A, full_matrices=True)
    if estrategia == 'Delgada':
        return np.linalg.svd(A, full_matrices=False)
    if estrategia == 'Truncada':
        if k >= rango:
            return np.linalg.svd(A, full_matrices=False)
        # v0 fija también la reproducibilidad de ARPACK.
        generador = np.random.default_rng(semilla)
        U, S, Vt = svds(A, k=k, v0=generador.normal(size=rango))
        orden = np.argsort(S)[::-1]
        return U[:, orden], S[orden], Vt[orden, :]
    if estrategia == 'Aleatorizada (HPC)':
        generador = np.random.default_rng(semilla)
        ancho = min(rango, k + int(p))
        omega = generador.normal(size=(A.shape[1], ancho))
        Q, _ = np.linalg.qr(A @ omega, mode='reduced')
        for _ in range(int(q)):
            Z, _ = np.linalg.qr(A.T @ Q, mode='reduced')
            Q, _ = np.linalg.qr(A @ Z, mode='reduced')
        Ub, S, Vt = np.linalg.svd(Q.T @ A, full_matrices=False)
        return (Q @ Ub)[:, :k], S[:k], Vt[:k, :]
    raise ValueError('Estrategia desconocida.')


def descomponer_imagen(A, estrategia, k, p=10, q=2, semilla=0):
    return [descomponer(c, estrategia, k, p, q, semilla) for c in canales(A)]


def medir(A, estrategia, k, p=10, q=2, semilla=0, hilos=1, repeticiones=1):
    """Mediana de bloques; cada bloque acumula al menos 0.2 s de CPU."""
    if hilos < 1 or repeticiones < 1:
        raise ValueError('Hilos y repeticiones deben ser positivos.')
    matrices = canales(A)
    validar_k(k, min(matrices[0].shape))
    if not all(c.size and np.isfinite(c).all() for c in matrices):
        raise ValueError('Las matrices deben ser finitas y no vacías.')
    if estrategia not in ESTRATEGIAS:
        raise ValueError('Estrategia desconocida.')
    if p < 0 or q < 0 or int(p) != p or int(q) != q:
        raise ValueError('p y q deben ser enteros no negativos.')
    if estrategia == 'Truncada' and k == min(matrices[0].shape):
        warnings.warn('Truncada: k alcanza el rango; se usa Delgada.', stacklevel=2)
    tiempos_cpu, tiempos_reales = [], []
    # Conversión y gestión de hilos quedan fuera del cronómetro.
    with threadpool_limits(limits=hilos, user_api='blas'):
        # Calentamiento sin cronómetro: la primera llamada inicializa BLAS y memoria.
        for c in matrices:
            svd_canal(c, estrategia, k, p, q, semilla)
        for _ in range(repeticiones):
            cantidad = 0
            cpu_inicio = time.process_time()
            real_inicio = time.perf_counter()
            while True:
                factores = [svd_canal(c, estrategia, k, p, q, semilla) for c in matrices]
                cantidad += 1
                cpu = time.process_time() - cpu_inicio
                if cpu >= 0.2:
                    break
            real = time.perf_counter() - real_inicio
            tiempos_cpu.append(cpu / cantidad)
            tiempos_reales.append(real / cantidad)
    factores = [recortar(f) for f in factores]
    return factores, float(np.median(tiempos_cpu)), float(np.median(tiempos_reales))


def valores_completos(A, hilos=1):
    with threadpool_limits(limits=hilos, user_api='blas'):
        return [np.linalg.svd(c, compute_uv=False) for c in canales(A)]


def curva_energia(valores, cuadrada=False):
    curvas = []
    for S in valores:
        pesos = np.asarray(S) ** (2 if cuadrada else 1)
        total = pesos.sum()
        # Una matriz nula ya se representa exactamente para cualquier k.
        curvas.append(np.cumsum(pesos) / total if total > 0 else np.ones(len(S)))
    return np.asarray(curvas)


def energia(valores, k, cuadrada=False):
    validar_k(k, len(valores[0]))
    return curva_energia(valores, cuadrada)[:, k - 1]


def k_objetivo(valores, porcentaje, cuadrada=False):
    if not 0 < porcentaje <= 100:
        raise ValueError('La energía objetivo debe estar entre 0 y 100 %.')
    curvas = curva_energia(valores, cuadrada)
    candidatos = np.flatnonzero(np.all(curvas >= porcentaje / 100 - 1e-12, axis=0))
    return int(candidatos[0] + 1) if len(candidatos) else len(valores[0])


def energia_factores(factores, valores, k, cuadrada=False):
    potencia = 2 if cuadrada else 1
    resultado = []
    for (_, S, _), completos in zip(factores, valores):
        total = np.sum(completos ** potencia)
        resultado.append(float(np.clip(np.sum(S[:k] ** potencia) / total, 0, 1)) if total else 1.0)
    return np.asarray(resultado)


def reconstruir(factores, k):
    reconstrucciones = []
    for U, S, Vt in factores:
        validar_k(k, len(S))
        reconstrucciones.append(np.clip((U[:, :k] * S[:k]) @ Vt[:k, :], 0, 255))
    return reconstrucciones[0] if len(reconstrucciones) == 1 else np.stack(reconstrucciones, axis=2)


def metricas(A, B):
    diferencia = np.asarray(A, dtype=float) - B
    mse = float(np.mean(diferencia ** 2))
    frobenius = float(np.linalg.norm(diferencia.ravel()))
    norma = float(np.linalg.norm(np.asarray(A).ravel()))
    return dict(mse=mse, frobenius=frobenius,
                error_relativo=frobenius / norma if norma else (0.0 if frobenius == 0 else float('inf')),
                psnr=float(10 * np.log10(255 ** 2 / mse)) if mse else float('inf'))


def tamanos(factores, k, m, n, bytes_original, precision='float32'):
    if precision not in ('float32', 'float64'):
        raise ValueError('La precisión debe ser float32 o float64.')
    datos = {}
    for c, (U, S, Vt) in enumerate(factores):
        validar_k(k, len(S))
        datos[f'U{c}'] = U[:, :k].astype(precision)
        datos[f'S{c}'] = S[:k].astype(precision)
        datos[f'Vt{c}'] = Vt[:k, :].astype(precision)
    memoria = BytesIO()
    np.savez_compressed(memoria, **datos)
    bytes_npz = memoria.tell()
    bytes_crudos = m * n * len(factores)  # Píxeles uint8 de la imagen procesada.
    return dict(porcentaje_datos=100 * k * (m + n + 1) / (m * n),
                bytes_npz=bytes_npz, bytes_original=bytes_original, bytes_crudos=bytes_crudos,
                porcentaje_archivo=100 * bytes_npz / bytes_original if bytes_original else None,
                porcentaje_crudos=100 * bytes_npz / bytes_crudos)


def k_limite(m, n):
    """Primer k entero que ocupa al menos el 100 % de datos teóricos."""
    return int(np.ceil(m * n / (m + n + 1)))


def experimentar(A, valores, imagen, bytes_original, estrategia, k, p=10, q=2,
                 semilla=0, hilos=1, repeticiones=1, precision='float32'):
    factores, cpu, real = medir(A, estrategia, k, p, q, semilla, hilos, repeticiones)
    B = reconstruir(factores, k)
    fila = dict(imagen=imagen, m=A.shape[0], n=A.shape[1], estrategia=estrategia,
                k=k, p=p, q=q, semilla=semilla, hilos=hilos, repeticiones=repeticiones,
                cpu=cpu, real=real, energia=float(energia_factores(factores, valores, k).mean()),
                energia2=float(energia_factores(factores, valores, k, True).mean()), precision=precision)
    fila.update(metricas(A, B))
    fila.update(tamanos(factores, k, *A.shape[:2], bytes_original, precision))
    return fila, B, factores


COLUMNAS = {
    'fecha': 'TEXT', 'imagen': 'TEXT', 'm': 'INTEGER', 'n': 'INTEGER',
    'estrategia': 'TEXT', 'k': 'INTEGER', 'p': 'INTEGER', 'q': 'INTEGER',
    'semilla': 'INTEGER', 'hilos': 'INTEGER', 'repeticiones': 'INTEGER',
    'cpu': 'REAL', 'real': 'REAL', 'energia': 'REAL', 'energia2': 'REAL',
    'mse': 'REAL', 'frobenius': 'REAL', 'error_relativo': 'REAL', 'psnr': 'REAL',
    'porcentaje_datos': 'REAL', 'bytes_npz': 'INTEGER', 'bytes_original': 'INTEGER',
    'bytes_crudos': 'INTEGER', 'porcentaje_archivo': 'REAL', 'porcentaje_crudos': 'REAL',
    'precision': 'TEXT'
}


def crear_tabla(conexion):
    campos = ', '.join(f'{nombre} {tipo}' for nombre, tipo in COLUMNAS.items())
    conexion.execute(f'CREATE TABLE IF NOT EXISTS experimentos (id INTEGER PRIMARY KEY, {campos})')


def guardar_experimentos(filas, ruta='resultados.db'):
    nombres = list(COLUMNAS)
    registros = []
    for fila in filas:
        fila = dict(fila)
        fila.setdefault('fecha', datetime.now().isoformat(timespec='seconds'))
        registros.append([fila.get(nombre) for nombre in nombres])
    # closing cierra la conexión; "conexion" en el with solo hace commit o rollback
    with closing(sqlite3.connect(ruta)) as conexion, conexion:
        crear_tabla(conexion)
        marcas = ','.join('?' for _ in nombres)
        conexion.executemany(f"INSERT INTO experimentos ({','.join(nombres)}) VALUES ({marcas})", registros)


def consultar_experimentos(ruta='resultados.db'):
    with closing(sqlite3.connect(ruta)) as conexion, conexion:
        crear_tabla(conexion)
        conexion.row_factory = sqlite3.Row
        return [dict(fila) for fila in conexion.execute('SELECT * FROM experimentos ORDER BY id DESC')]


def borrar_experimentos(ids=None, ruta='resultados.db'):
    with closing(sqlite3.connect(ruta)) as conexion, conexion:
        crear_tabla(conexion)
        if ids is None:
            conexion.execute('DELETE FROM experimentos')
        else:
            conexion.executemany('DELETE FROM experimentos WHERE id=?', [(int(i),) for i in ids])
