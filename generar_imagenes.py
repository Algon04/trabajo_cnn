"""
generar_imagenes.py — v3
-------------------------
- Graduadas: de market_data + market_data_validation, hasta TARGET_IMAGES validas
- No graduadas: mismo numero que graduadas validas, repone errores automaticamente
- Imagen: marketCap (azul) + holders (amarillo) | buyVol (verde) vs sellVol (rojo)
- Compatible con torch ImageFolder: images/graduated/ y images/not_graduated/
"""

import os
import gc
import pickle
import random
import datetime
import psutil
import numpy as np
import pandas as pd
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool
import multiprocessing as mp

# ==============================================================
# CONFIGURACION
# ==============================================================

DB_CONNECTION = "postgresql://postgres:postgres@localhost:5432/database1"
WINDOW_SIZE   = 180
IMG_SIZE      = 224
OUTPUT_DIR    = "images"
TARGET_IMAGES = 15000     # imagenes validas por clase
MIN_TIMESTEPS = 180
LOG_EVERY     = 200
SAVE_EVERY    = 1000
PROGRESS_FILE = "progreso_imagenes.pkl"

BG_COLOR   = (13,  17,  23)
MC_COLOR   = (88,  166, 255)
HOL_COLOR  = (240, 192, 96)
BUY_COLOR  = (63,  185, 80)
SELL_COLOR = (248, 81,  73)
SEP_COLOR  = (48,  54,  61)
TOP_RATIO  = 0.60

os.makedirs(os.path.join(OUTPUT_DIR, "graduated"),     exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "not_graduated"), exist_ok=True)


# ==============================================================
# HELPERS
# ==============================================================

def guardar_progreso(procesados):
    with open(PROGRESS_FILE, "wb") as f:
        pickle.dump(procesados, f)

def cargar_progreso():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "rb") as f:
            return pickle.load(f)
    return set()

def mem_pct():
    return psutil.virtual_memory().percent

def norm(arr):
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-9:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)


# ==============================================================
# GENERACION DE IMAGEN
# ==============================================================

def generar_imagen(df, coin_id, label):
    W, H    = IMG_SIZE, IMG_SIZE
    top_h   = int(H * TOP_RATIO)
    bot_h   = H - top_h
    mid_vol = top_h + bot_h // 2

    img  = np.full((H, W, 3), BG_COLOR, dtype=np.uint8)
    n    = len(df)
    x_px = np.linspace(0, W - 1, n).astype(int)

    mc       = norm(df["marketCap"].fillna(0).values)
    holders  = norm(df["holders"].fillna(0).values)
    buy_vol  = norm(df["buyVol"].fillna(0).values)
    sell_vol = norm(df["sellVol"].fillna(0).values)

    def draw_line(values, y0, y1, color, thickness=1):
        h_panel = y1 - y0
        y_px = np.clip((y0 + (1.0 - values) * (h_panel - 1)).astype(int), y0, y1 - 1)
        for i in range(n):
            x, y = x_px[i], y_px[i]
            for dy in range(-thickness, thickness + 1):
                yy = y + dy
                if y0 <= yy < y1:
                    img[yy, x] = color
            if i < n - 1:
                y_next = y_px[i + 1]
                lo, hi = min(y, y_next), max(y, y_next)
                for yy in range(lo, hi + 1):
                    if y0 <= yy < y1:
                        img[yy, x] = color

    draw_line(mc,      0, top_h, MC_COLOR,  thickness=1)
    draw_line(holders, 0, top_h, HOL_COLOR, thickness=0)
    img[top_h - 1:top_h + 1, :] = SEP_COLOR

    max_bar = bot_h // 2 - 1
    for i, x in enumerate(x_px):
        bv = int(buy_vol[i]  * max_bar)
        sv = int(sell_vol[i] * max_bar)
        if bv > 0: img[mid_vol - bv:mid_vol, x] = BUY_COLOR
        if sv > 0: img[mid_vol:mid_vol + sv, x]  = SELL_COLOR

    carpeta = "graduated" if label == 1 else "not_graduated"
    Image.fromarray(img).save(
        os.path.join(OUTPUT_DIR, carpeta, f"{coin_id}.png"), optimize=True
    )


# ==============================================================
# WORKER — engine creado una vez por proceso
# ==============================================================

_engine = None

def worker_init():
    global _engine
    _engine = create_engine(DB_CONNECTION, poolclass=NullPool)


def fetch_and_generate(coin_id, table, label):
    global _engine
    try:
        query = f"""
            SELECT "marketCap", "buyVol", "sellVol", "holders"
            FROM {table}
            WHERE id = '{coin_id}'
            ORDER BY timestamp ASC
            LIMIT {WINDOW_SIZE}
        """
        df = pd.read_sql_query(query, _engine)
    except Exception as e:
        print(f"BD [{table}] {coin_id}: {e}")
        return False
    if len(df) < MIN_TIMESTEPS:
        return False
    try:
        generar_imagen(df, coin_id, label)
    except Exception as e:
        print(f"IMG {coin_id}: {e}")
        return False
    return True


def process_coin(args):
    coin_id, tables, label, lock, progress, total = args
    ok = False
    for table in tables:
        if fetch_and_generate(coin_id, table, label):
            ok = True
            break
    with lock:
        progress.value += 1
        if progress.value % LOG_EVERY == 0:
            pct = progress.value / total * 100
            print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] "
                  f"{progress.value}/{total} ({pct:.1f}%) | RAM {mem_pct():.0f}%")
    return coin_id, ok


# ==============================================================
# HELPERS BD
# ==============================================================

def get_ids_from(table):
    engine = create_engine(DB_CONNECTION, poolclass=NullPool)
    try:
        ids = pd.read_sql_query(f"SELECT id FROM {table} GROUP BY id", engine)['id'].tolist()
    except Exception as e:
        print(f"Error leyendo {table}: {e}")
        ids = []
    engine.dispose()
    return ids

def get_graduated_ids():
    engine = create_engine(DB_CONNECTION, poolclass=NullPool)
    grad = set()
    for table in ("market_data_graduated_validation", "market_data_graduated"):
        try:
            ids = pd.read_sql_query(f"SELECT DISTINCT id FROM {table}", engine)['id'].tolist()
            grad.update(ids)
        except Exception as e:
            print(f"No se pudo leer {table}: {e}")
    engine.dispose()
    return grad


# ==============================================================
# MAIN
# ==============================================================

def main():
    print("=" * 60)
    print("GENERADOR DE IMAGENES PARA CNN  (v3)")
    print("=" * 60)
    print(f"  Target por clase: {TARGET_IMAGES:,}")
    print(f"  Window:           {WINDOW_SIZE} timesteps")
    print(f"  Image size:       {IMG_SIZE}x{IMG_SIZE} px")
    print(f"  Output:           {OUTPUT_DIR}/\n")

    print("Obteniendo IDs...")
    ids_validation = set(get_ids_from("market_data_validation"))
    ids_main       = set(get_ids_from("market_data"))
    all_ids        = ids_validation | ids_main
    graduated      = get_graduated_ids()

    print(f"  market_data:            {len(ids_main):,}")
    print(f"  market_data_validation: {len(ids_validation):,}")
    print(f"  Total unicos:           {len(all_ids):,}")
    print(f"  Graduadas conocidas:    {len(graduated):,}")

    procesados = cargar_progreso()

    ya_grad    = set(f.replace(".png","") for f in os.listdir(os.path.join(OUTPUT_DIR, "graduated")))
    ya_no_grad = set(f.replace(".png","") for f in os.listdir(os.path.join(OUTPUT_DIR, "not_graduated")))
    print(f"  graduated en disco:     {len(ya_grad):,}")
    print(f"  not_graduated en disco: {len(ya_no_grad):,}\n")

    random.seed(42)

    def tablas_para(coin_id):
        t = []
        if coin_id in ids_validation: t.append("market_data_validation")
        if coin_id in ids_main:       t.append("market_data")
        return t

    # --- Candidatas graduadas ---
    grad_candidatas = [i for i in graduated if i not in ya_grad]
    random.shuffle(grad_candidatas)
    grad_candidatas = grad_candidatas[:min(len(grad_candidatas), TARGET_IMAGES + 2000)]

    # --- Candidatas no graduadas (de ambas tablas, muchas para reponer errores) ---
    no_grad_all = list((all_ids - graduated) - ya_no_grad)
    random.shuffle(no_grad_all)
    no_grad_candidatas = no_grad_all[:min(len(no_grad_all), TARGET_IMAGES * 2)]

    trabajo_grad    = [(i, tablas_para(i), 1) for i in grad_candidatas]
    trabajo_no_grad = [(i, tablas_para(i), 0) for i in no_grad_candidatas]

    print(f"  Candidatas graduated:     {len(trabajo_grad):,}")
    print(f"  Candidatas not_graduated: {len(trabajo_no_grad):,}")

    ctx       = mp.get_context("spawn")
    manager   = ctx.Manager()
    lock      = manager.Lock()
    n_workers = max(1, mp.cpu_count() - 1)
    print(f"\n{n_workers} workers...\n")

    def procesar_fase(trabajo, clase_nombre, target):
        progress  = manager.Value('i', 0)
        total     = len(trabajo)
        args_list = [(cid, tabs, lbl, lock, progress, total)
                     for cid, tabs, lbl in trabajo]
        validas = 0
        errores = 0
        completados = set()

        with ctx.Pool(processes=n_workers, initializer=worker_init) as pool:
            for coin_id, ok in pool.imap_unordered(process_coin, args_list, chunksize=20):
                if ok:
                    validas += 1
                    completados.add(coin_id)
                else:
                    errores += 1
                if (validas + errores) % SAVE_EVERY == 0:
                    guardar_progreso(procesados | completados)
                    gc.collect()
                if validas >= target:
                    pool.terminate()
                    break

        guardar_progreso(procesados | completados)
        print(f"  {clase_nombre}: {validas:,} validas | {errores:,} errores")
        return validas

    t0 = datetime.datetime.now()

    print("Fase 1: GRADUADAS")
    n_grad = procesar_fase(trabajo_grad, "graduated", TARGET_IMAGES)

    print("\nFase 2: NO GRADUADAS")
    n_no_grad = procesar_fase(trabajo_no_grad, "not_graduated", n_grad)

    elapsed = int((datetime.datetime.now() - t0).total_seconds())
    g  = len(os.listdir(os.path.join(OUTPUT_DIR, "graduated")))
    ng = len(os.listdir(os.path.join(OUTPUT_DIR, "not_graduated")))

    print(f"\n{'='*60}")
    print(f"  Tiempo:        {elapsed//60}m {elapsed%60}s")
    print(f"  graduated:     {g:,}")
    print(f"  not_graduated: {ng:,}")
    print(f"  Total:         {g + ng:,}")
    print(f"\n  dataset = ImageFolder('{OUTPUT_DIR}', transform=...)")


if __name__ == "__main__":
    main()