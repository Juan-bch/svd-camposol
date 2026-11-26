"""Demostración interactiva: compresión SVD de frutas de Camposol."""

from io import BytesIO
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

import svd_motor as motor

RAIZ = Path(__file__).resolve().parent
BASE = str(RAIZ / 'resultados.db')
st.set_page_config(page_title='Camposol · SVD', layout='wide')


def abrir(datos, lado, gris):
    try:
        with Image.open(BytesIO(datos)) as imagen:
            imagen = ImageOps.exif_transpose(imagen)
            imagen = imagen.convert('L' if gris else 'RGB')
            imagen.thumbnail((lado, lado), Image.Resampling.LANCZOS)
            return np.asarray(imagen, dtype=np.float64)
    except Exception as error:
        raise ValueError(f'Imagen inválida: {error}') from error


cargar = st.cache_data(max_entries=8)(abrir)


def leer_fuente(fuente):
    return fuente.read_bytes() if isinstance(fuente, Path) else fuente.getvalue()


@st.cache_data(show_spinner=False, max_entries=1000)
def rango_imagen(clave, lado, _fuente):
    # Solo guarda un entero: el lote no relee las imágenes en cada interacción.
    return min(abrir(leer_fuente(_fuente), lado, True).shape[:2])


@st.cache_data(max_entries=32)
def espectro(A, _hilos):
    return motor.valores_completos(A, _hilos)


@st.cache_data(show_spinner=False, max_entries=3)
def comparar(A, valores, nombre, bytes_original, estrategias, k, p, q, semilla,
             hilos, repeticiones, precision, medicion):
    resultados = []
    for estrategia in estrategias:
        fila, B, factores = motor.experimentar(A, valores, nombre, bytes_original, estrategia, k,
                                               p, q, semilla, hilos, repeticiones, precision)
        # Los factores no se guardan en caché; solo las energías que se muestran.
        resultados.append((fila, B, motor.energia_factores(factores, valores, k),
                           motor.energia_factores(factores, valores, k, True)))
    return resultados


def png(A):
    memoria = BytesIO()
    Image.fromarray(np.rint(A).astype(np.uint8)).save(memoria, format='PNG')
    return memoria.getvalue()


def exportar(tabla, nombre, clave):
    st.download_button('Descargar CSV', tabla.to_csv(index=False).encode('utf-8-sig'),
                       nombre, 'text/csv', key=clave)


def graficar(tabla, x, y):
    st.line_chart(tabla.pivot(index=x, columns='estrategia', values=y), x_label=x, y_label=y)


def lista_enteros(texto):
    try:
        numeros = sorted(set(int(x.strip()) for x in texto.split(',') if x.strip()))
    except ValueError:
        numeros = []
    if not numeros or min(numeros) < 1:
        raise ValueError('Ingrese enteros positivos separados por comas.')
    return numeros


def principal():
    st.title('Compresión de frutas con SVD · Camposol')
    st.caption('Álgebra Lineal Computacional · imágenes RGB o grises · valores entre 0 y 255')
    archivos = {}
    for carpeta in (RAIZ, RAIZ / 'dataset'):
        if carpeta.is_dir():
            for ruta in sorted(carpeta.iterdir()):
                if ruta.is_file() and ruta.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.webp'):
                    archivos[str(ruta.relative_to(RAIZ))] = ruta

    with st.sidebar:
        st.header('Parámetros')
        subidas = st.file_uploader('Subir imágenes', type=['png', 'jpg', 'jpeg', 'bmp', 'webp'],
                                   accept_multiple_files=True)
        for i, archivo in enumerate(subidas):
            archivos[f'Subida {i + 1}: {archivo.name}'] = archivo
        if not archivos:
            st.info('Agregue una imagen al proyecto, a dataset/ o use el cargador.')
            st.stop()
        nombre = st.selectbox('Imagen', list(archivos))
        lado = st.number_input('Lado máximo (píxeles)', 16, 2048, 256, 16)
        gris = st.radio('Canales', ['Color', 'Gris']) == 'Gris'
        estrategias = st.multiselect('Estrategias', motor.ESTRATEGIAS,
                                     default=['Delgada', 'Aleatorizada (HPC)'])
        p = st.number_input('Sobremuestreo p', 0, 200, 10)
        q = st.number_input('Iteraciones de potencia q', 0, 20, 2)
        semilla = st.number_input('Semilla', 0, 2147483647, 42)
        hilos = st.number_input('Hilos BLAS', 1, 64, 1)
        repeticiones = st.number_input('Repeticiones (mediana de bloques)', 1, 30, 3)
        precision = st.selectbox('Precisión del archivo NPZ', ['float32', 'float64'])

    def leer(nombre_imagen):
        return leer_fuente(archivos[nombre_imagen])

    datos = leer(nombre)
    A = cargar(datos, lado, gris)
    m, n = A.shape[:2]
    rango = min(m, n)
    valores = espectro(A, hilos)
    with st.sidebar:
        modo = st.radio('Elegir k', ['Manual', 'Por % de energía objetivo'])
        cuadrada = st.checkbox('Objetivo con sigma² (en vez de sigma)')
        if modo == 'Manual':
            # Ambos controles comparten el valor mediante callbacks.
            st.session_state['k_numero'] = min(rango, max(1, st.session_state.get('k_numero', min(20, rango))))
            st.session_state['k_slider'] = st.session_state['k_numero']

            def desde_slider():
                st.session_state['k_numero'] = st.session_state['k_slider']

            def desde_numero():
                st.session_state['k_slider'] = st.session_state['k_numero']

            if rango > 1:
                st.slider('k', 1, rango, key='k_slider', on_change=desde_slider)
            k = st.number_input('k numérico', 1, rango, key='k_numero', on_change=desde_numero)
        else:
            objetivo = st.number_input('Energía objetivo (%) en todos los canales', 0.01, 100.0, 90.0)
            k = motor.k_objetivo(valores, objetivo, cuadrada)
        if st.button('Volver a medir tiempos'):
            st.session_state['medicion'] = st.session_state.get('medicion', 0) + 1
        st.caption('Cada repetición acumula ≥0.2 s de CPU y divide por el número de SVD. '
                   'El espectro completo, la reconstrucción y la escritura quedan fuera del tiempo.')

    e1, e2 = motor.energia(valores, k), motor.energia(valores, k, True)
    columnas = st.columns(4)
    columnas[0].metric('k / rango máximo', f'{k} / {rango}')
    columnas[1].metric('Energía ideal Σσ (promedio)', f'{100 * e1.mean():.3f} %')
    columnas[2].metric('Energía ideal Σσ² (promedio)', f'{100 * e2.mean():.3f} %')
    columnas[3].metric('Datos teóricos', f'{100 * k * (m + n + 1) / (m * n):.2f} %')
    etiquetas = ['Gris'] if gris else ['R', 'G', 'B']
    st.caption(f'{m} × {n} · deja de comprimir datos teóricos desde k = {motor.k_limite(m, n)}. '
               'Ese límite cuenta escalares; los bytes reales dependen de la precisión y del contenido.')
    st.dataframe(pd.DataFrame({'canal': etiquetas, 'energía ideal σ (%)': 100 * e1,
                               'energía ideal σ² (%)': 100 * e2}), hide_index=True)
    if 'Truncada' in estrategias and k == rango:
        st.warning('Truncada requiere k < rango máximo: se usará Delgada para este k.')
    if modo != 'Manual':
        st.caption('k objetivo se obtiene del espectro exacto. La energía capturada por la SVD '
                   'aleatorizada puede ser menor; se muestra en Comparar.')
    comparar_tab, curvas_tab, escala_tab, lote_tab, base_tab, teoria_tab = st.tabs(
        ['Comparar', 'Curvas', 'Escalabilidad', 'Pruebas masivas', 'Base de datos', 'Teoría'])

    with comparar_tab:
        if not estrategias:
            st.info('Seleccione al menos una estrategia para comparar.')
        else:
            with st.spinner('Calculando y midiendo descomposiciones…'):
                resultados = comparar(A, valores, nombre, len(datos), estrategias, k, p, q,
                                      semilla, hilos, repeticiones, precision,
                                      st.session_state.get('medicion', 0))
            referencia = estrategias.index('Tradicional') if 'Tradicional' in estrategias else 0
            cpu_base = resultados[referencia][0]['cpu']
            real_base = resultados[referencia][0]['real']
            filas = []
            st.image(A.astype(np.uint8), caption='Original procesado', width=350)
            for fila, B, capturada, capturada2 in resultados:
                fila = dict(fila)
                fila['aceleracion_cpu'] = cpu_base / fila['cpu']
                fila['aceleracion_real'] = real_base / fila['real']
                filas.append(fila)
                st.subheader(fila['estrategia'])
                izq, der = st.columns(2)
                izq.image(np.rint(B).astype(np.uint8), caption=f'Reconstrucción k={k}', width=350)
                error = np.abs(A - B)
                maximo = error.max()
                der.image((255 * error / maximo).astype(np.uint8) if maximo else error.astype(np.uint8),
                          caption=f'Error absoluto amplificado (máximo {maximo:.3g})', width=350)
                st.caption('Energía capturada por canal: ' + '; '.join(
                    f'{canal}: σ={100 * a:.3f} %, σ²={100 * b:.3f} %' for canal, a, b in zip(
                        etiquetas, capturada, capturada2)))
                st.download_button('Descargar reconstrucción PNG', png(B),
                                   f'{Path(nombre).stem}_{fila["estrategia"]}_{k}.png', 'image/png',
                                   key=f'png_{fila["estrategia"]}')
            tabla = pd.DataFrame(filas)
            st.caption(f'Tiempos en segundos; aceleración respecto a {estrategias[referencia]}. '
                       'cpu suma el trabajo de todos los hilos; real es el tiempo de espera. '
                       'Energías en fracción 0–1; errores sobre píxeles flotantes recortados. '
                       'float32/64 afecta solo al NPZ; el cálculo usa float64. '
                       'bytes_original corresponde al archivo de entrada; bytes_crudos al tamaño procesado uint8.')
            st.dataframe(tabla, hide_index=True)
            if st.button('Guardar comparación en SQLite'):
                motor.guardar_experimentos(filas, BASE)
                st.success('Comparación guardada.')
        if st.button('Verificar k = rango en estrategias seleccionadas'):
            pruebas = []
            for estrategia in estrategias:
                with motor.threadpool_limits(limits=hilos, user_api='blas'):
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        factores = motor.descomponer_imagen(A, estrategia, rango, p, q, semilla)
                pruebas.append(dict(estrategia=estrategia, **motor.metricas(A, motor.reconstruir(factores, rango))))
            st.dataframe(pd.DataFrame(pruebas), hide_index=True)
            st.caption('A rango completo, Frobenius debe ser cercano a cero (redondeo de float64).')

    with curvas_tab:
        indices = np.arange(1, rango + 1)
        st.write('Valores singulares completos por canal')
        st.line_chart(pd.DataFrame(np.asarray(valores).T, index=indices, columns=etiquetas), x_label='k')
        st.write('Energía acumulada exacta (promedio de canales)')
        st.line_chart(pd.DataFrame({'Σσ (%)': 100 * motor.curva_energia(valores).mean(axis=0),
                                    'Σσ² (%)': 100 * motor.curva_energia(valores, True).mean(axis=0)}, index=indices), x_label='k')
        # La cola espectral da el error óptimo antes de recortar píxeles.
        cola = np.maximum(0, np.asarray(valores) ** 2).sum(axis=0)
        residuos = np.maximum(0, np.cumsum(cola[::-1])[::-1] - cola)
        mse = residuos / A.size
        psnr = np.full(rango, np.inf)
        np.divide(255 ** 2, mse, out=psnr, where=mse > 0)
        psnr = 10 * np.log10(psnr)
        st.caption('Curvas óptimas exactas antes del recorte 0–255. PSNR infinito se omite del gráfico.')
        st.line_chart(pd.DataFrame({'MSE óptimo': mse}, index=indices), x_label='k')
        st.line_chart(pd.DataFrame({'PSNR óptimo (dB)': np.where(np.isfinite(psnr), psnr, np.nan)}, index=indices), x_label='k')
        st.line_chart(pd.DataFrame({'Datos (%)': 100 * indices * (m + n + 1) / (m * n)}, index=indices), x_label='k')
        texto_k = st.text_input('k para curvas medidas por estrategia', f'1,{k},{rango}', key='curva_k')
        firma_curvas = (nombre, datos, lado, gris, tuple(estrategias), texto_k, p, q, semilla, hilos, repeticiones, precision)
        if st.button('Medir curvas CPU, MSE y PSNR'):
            try:
                ks = lista_enteros(texto_k)
                if max(ks) > rango:
                    raise ValueError(f'Los k de las curvas deben ser ≤ {rango}.')
                registros = []
                progreso = st.progress(0.0)
                total = len(ks) * len(estrategias)
                for ki in ks:
                    for estrategia in estrategias:
                        fila, _, _ = motor.experimentar(A, valores, nombre, len(datos), estrategia,
                                                       ki, p, q, semilla, hilos, repeticiones, precision)
                        registros.append(fila)
                        progreso.progress(len(registros) / total)
                st.session_state['curvas'] = (firma_curvas, registros)
            except Exception as error:
                st.error(f'No se pudieron medir las curvas: {error}')
        guardadas = st.session_state.get('curvas')
        if guardadas and guardadas[0] == firma_curvas and guardadas[1]:
            tabla_curvas = pd.DataFrame(guardadas[1])
            for metrica in ['cpu', 'mse', 'psnr']:
                graficar(tabla_curvas.replace([np.inf, -np.inf], np.nan), 'k', metrica)
            st.dataframe(tabla_curvas, hide_index=True)

    with escala_tab:
        st.caption('Matrices aleatorias independientes por tamaño. CPU en segundos; '
                   'm = tamaño y n = tamaño × proporción (m y n hasta 2048). '
                   'cpu suma el trabajo de todos los hilos; real es el tiempo de espera. '
                   'No se calculan métricas de imagen.')
        texto_tamanos = st.text_input('Tamaños m separados por comas', '64,128,256')
        proporcion = st.number_input('Proporción n/m', 0.1, 5.0, 1.0, 0.1)
        k_escala = st.number_input('k de escalabilidad (limitado al rango de cada matriz)', 1, 4096, 20)
        firma_escala = (texto_tamanos, proporcion, k_escala, tuple(estrategias), p, q, semilla, hilos, repeticiones)
        if st.button('Ejecutar escalabilidad'):
            try:
                tamanos = lista_enteros(texto_tamanos)
                formas = [(t, max(1, round(t * proporcion))) for t in tamanos]
                if any(max(forma) > 2048 for forma in formas):
                    raise ValueError('m y n deben ser ≤ 2048; reduzca los tamaños o la proporción n/m.')
                registros = []
                progreso = st.progress(0.0)
                for tamano, columnas in formas:
                    matriz = np.random.default_rng(semilla).normal(size=(tamano, columnas))
                    ki = min(k_escala, tamano, columnas)
                    for estrategia in estrategias:
                        _, cpu, real = motor.medir(matriz, estrategia, ki, p, q, semilla, hilos, repeticiones)
                        registros.append(dict(m=tamano, n=columnas, k=ki, estrategia=estrategia,
                                              cpu=cpu, real=real))
                        progreso.progress(len(registros) / (len(tamanos) * len(estrategias)))
                st.session_state['escala'] = (firma_escala, registros)
            except Exception as error:
                st.error(f'No se pudo ejecutar la escalabilidad: {error}')
        guardada = st.session_state.get('escala')
        if guardada and guardada[0] == firma_escala and guardada[1]:
            tabla_escala = pd.DataFrame(guardada[1])
            graficar(tabla_escala, 'm', 'cpu')
            st.dataframe(tabla_escala, hide_index=True)

    with lote_tab:
        st.caption('Todas las imágenes del selector × k válidos × estrategias × repeticiones. '
                   'Cada ejecución usa un bloque de ≥0.2 s CPU; la mediana interna es 1. '
                   'El resumen calcula media y desviación entre las repeticiones externas.')
        texto_lote = st.text_input('Lista de k del lote', '5,10,20,50')
        limite = st.slider('Máximo de ejecuciones', 1, 2000, 500)
        tareas = []
        omitidos = []
        try:
            ks_lote = lista_enteros(texto_lote)
            for nombre_lote in archivos:
                try:
                    fuente = archivos[nombre_lote]
                    if isinstance(fuente, Path):
                        info = fuente.stat()
                        clave = (str(fuente), info.st_mtime_ns, info.st_size)
                    else:
                        clave = fuente.file_id
                    rango_lote = rango_imagen(clave, lado, fuente)
                    for ki in ks_lote:
                        if ki <= rango_lote:
                            for estrategia in estrategias:
                                for repeticion in range(repeticiones):
                                    tareas.append((nombre_lote, ki, estrategia, repeticion))
                        else:
                            omitidos.append(f'{nombre_lote}: k={ki} fuera del rango')
                except Exception as error:
                    omitidos.append(f'{nombre_lote}: {error}')
        except ValueError as error:
            st.warning(str(error))
        st.metric('Ejecuciones previstas', len(tareas))
        if omitidos:
            st.warning('Se omiten: ' + '; '.join(omitidos))
        if len(tareas) > limite:
            st.warning('El lote supera el máximo; reduzca la lista o aumente el límite.')
        if st.button('Ejecutar lote', disabled=not tareas or len(tareas) > limite):
            filas_lote, errores = [], []
            progreso = st.progress(0.0)
            for indice, (nombre_lote, ki, estrategia, repeticion) in enumerate(tareas):
                try:
                    datos_lote = leer(nombre_lote)
                    matriz = cargar(datos_lote, lado, gris)
                    espectros = espectro(matriz, hilos)
                    fila, _, _ = motor.experimentar(matriz, espectros, nombre_lote, len(datos_lote),
                                                   estrategia, ki, p, q, semilla, hilos, 1, precision)
                    filas_lote.append(fila)
                except Exception as error:
                    errores.append(f'{nombre_lote}, {estrategia}, k={ki}: {error}')
                progreso.progress((indice + 1) / len(tareas))
            st.session_state['lote'] = filas_lote
            st.session_state['errores_lote'] = errores
        filas_lote = st.session_state.get('lote', [])
        if filas_lote:
            st.write('Último lote ejecutado (los parámetros usados están en la tabla)')
            tabla_lote = pd.DataFrame(filas_lote)
            st.dataframe(tabla_lote, hide_index=True)
            finitos = tabla_lote.replace([np.inf, -np.inf], np.nan)
            resumen = finitos.groupby(['imagen', 'estrategia', 'k'])[
                ['cpu', 'real', 'energia', 'energia2', 'mse', 'psnr', 'bytes_npz']].agg(['mean', 'std'])
            st.dataframe(resumen)
            st.caption('Con una sola observación, la desviación muestral no está definida (NaN). '
                       'El PSNR infinito (error cero) se excluye del resumen.')
            exportar(tabla_lote, 'lote_svd.csv', 'csv_lote')
            exportar(resumen.reset_index().set_axis(
                ['_'.join(x).strip('_') for x in resumen.reset_index().columns], axis=1),
                'resumen_svd.csv', 'csv_resumen')
            if st.button('Guardar último lote en SQLite'):
                motor.guardar_experimentos(filas_lote, BASE)
                st.success(f'{len(filas_lote)} experimentos guardados.')
        for error in st.session_state.get('errores_lote', []):
            st.error(error)

    with base_tab:
        tabla_base = pd.DataFrame(motor.consultar_experimentos(BASE))
        if tabla_base.empty:
            st.info('Todavía no hay experimentos guardados.')
        else:
            imagenes_filtro = st.multiselect('Filtrar imágenes', sorted(tabla_base.imagen.unique()))
            estrategias_filtro = st.multiselect('Filtrar estrategias', sorted(tabla_base.estrategia.unique()))
            k_min = st.number_input('k mínimo en base', 1, value=1)
            k_max = st.number_input('k máximo en base', 1, value=int(tabla_base.k.max()))
            filtrada = tabla_base[tabla_base.k.between(k_min, k_max)]
            if imagenes_filtro:
                filtrada = filtrada[filtrada.imagen.isin(imagenes_filtro)]
            if estrategias_filtro:
                filtrada = filtrada[filtrada.estrategia.isin(estrategias_filtro)]
            st.dataframe(filtrada, hide_index=True)
            exportar(filtrada, 'experimentos.csv', 'csv_base')
            confirmar = st.checkbox('Confirmo borrar todos los registros visibles con estos filtros')
            if st.button('Borrar registros visibles', disabled=not confirmar or filtrada.empty):
                motor.borrar_experimentos(filtrada.id.tolist(), BASE)
                st.rerun()

    with teoria_tab:
        st.latex(r'A=U\Sigma V^T,\qquad A_k=U_{[:,1:k]}\Sigma_{1:k,1:k}V^T_{[1:k,:]}')
        st.latex(r'E_1(k)=\frac{\sum_{i=1}^k\sigma_i}{\sum_{i=1}^r\sigma_i},\qquad E_2(k)=\frac{\sum_{i=1}^k\sigma_i^2}{\sum_{i=1}^r\sigma_i^2}')
        st.latex(r'\mathrm{MSE}=\frac{\|A-\widehat A_k\|_F^2}{mnc},\quad \mathrm{PSNR}=10\log_{10}\frac{255^2}{\mathrm{MSE}},\quad e_{rel}=\frac{\|A-\widehat A_k\|_F}{\|A\|_F}')
        st.latex(r'\%\mathrm{datos}=100\frac{k(m+n+1)}{mn},\quad k_{lim}=\left\lceil\frac{mn}{m+n+1}\right\rceil')
        st.write('r = min(m,n) es el rango máximo; el rango algebraico puede ser menor. '
                 'c es 1 o 3. El denominador de energía siempre usa todos los valores singulares '
                 'exactos por canal, calculados fuera del cronómetro; se promedian las fracciones de los canales. '
                 'Para una matriz nula se adopta energía 1 porque ya está representada exactamente.')
        st.write('Tradicional calcula U y V completos; Delgada conserva solo las dimensiones necesarias; '
                 'Truncada usa ARPACK para los k mayores valores (si k=r usa Delgada); '
                 'Aleatorizada aproxima el subespacio dominante con una proyección gaussiana, QR y una SVD pequeña.')
        st.write('k controla detalle y almacenamiento. p agrega columnas de exploración; q refina el '
                 'subespacio con pasos Aᵀ y A y QR en cada paso. La semilla reproduce la proyección y '
                 'el inicio de ARPACK. Más p o q suele mejorar la aproximación con mayor costo. '
                 'El objetivo de energía elige el menor k que cumple el porcentaje en todos los canales.')
        st.write('Lado máximo reduce el trabajo y puede perder detalle antes de SVD. Gris usa un canal; '
                 'color usa tres SVD. Hilos limita BLAS; más hilos pueden añadir sobrecosto en matrices pequeñas. '
                 'Repeticiones estabiliza la mediana; tiempo CPU suma trabajo de los hilos y tiempo real mide '
                 'espera del usuario. Aceleración = tiempo de referencia / tiempo de la estrategia.')
        st.write('float32 o float64 elige el almacenamiento de factores, no la precisión del cálculo. '
                 'NPZ comprime los factores en memoria; su tamaño incluye metadatos. El porcentaje teórico '
                 'cuenta escalares, mientras los píxeles crudos usan un byte y los factores 4 u 8 bytes. '
                 'Un JPEG original puede ser mucho menor que el NPZ. Las métricas se calculan antes de '
                 'redondear al PNG y después del recorte 0–255; PSNR es infinito si MSE es cero.')


if __name__ == '__main__':
    try:
        principal()
    except Exception as error:
        st.error(f'No se pudo completar la operación: {error}. Revise la imagen y los parámetros.')
