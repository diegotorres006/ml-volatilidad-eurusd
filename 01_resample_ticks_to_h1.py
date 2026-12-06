#!/usr/bin/env python3
"""
01_resample_ticks_to_h1.py
--------------------------
Procesa el dataset masivo de ticks (18.47 GB) en bloques controlados (chunking)
sin saturar la memoria RAM.

Genera velas horarias H1 con variables de microestructura:
- Open, High, Low, Close (Mid)
- Tick_Count (proxy de volumen/actividad institucional)
- Avg_Spread (liquidez media)
- Max_Spread (estrés o iliquidez por noticias)
- Intrabar_RV (volatilidad realizada instantánea acumulada dentro de la hora)
"""

import os
import sys
import time
import numpy as np
import pandas as pd

SOURCE_FILE = r"C:\cTraderLogs\EURUSD DATASET.csv"
OUTPUT_DIR = r"C:\cTraderLogs\PROYECTO_ML_VOLATILIDAD"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "eurusd_h1_features.csv")
CHUNK_SIZE = 1_000_000  # 1 millón de ticks por iteración (~60 MB de RAM por chunk)

def process_ticks_to_h1(max_chunks=None):
    if not os.path.exists(SOURCE_FILE):
        print(f"Error: No se encuentra {SOURCE_FILE}")
        return

    print("================================================================================")
    print("PROCESADOR DE TICKS -> VELAS HORARIAS H1 (DATA ENGINEERING)")
    print(f"Origen:  {SOURCE_FILE}")
    print(f"Destino: {OUTPUT_FILE}")
    print(f"Tamaño de bloque: {CHUNK_SIZE:,} filas por lote")
    print("================================================================================")

    start_time = time.time()
    chunk_count = 0
    total_ticks = 0
    
    # Acumulador por hora
    hourly_bars = {}

    # Columnas que necesitamos
    usecols = ['Time', 'Mid', 'Spread']

    for chunk in pd.read_csv(SOURCE_FILE, usecols=usecols, chunksize=CHUNK_SIZE):
        chunk_count += 1
        total_ticks += len(chunk)
        
        # Parsear fechas y redondear a la hora
        chunk['Time'] = pd.to_datetime(chunk['Time'])
        chunk['Hour'] = chunk['Time'].dt.floor('h')
        
        # Agrupar por hora dentro del bloque
        grouped = chunk.groupby('Hour')
        
        for hour, group in grouped:
            mid_prices = group['Mid'].values
            spreads = group['Spread'].values
            
            # Retornos logarítmicos instantáneos dentro del grupo para volatilidad de microestructura
            if len(mid_prices) > 1:
                log_rets = np.diff(np.log(mid_prices))
                sum_sq_ret = np.sum(log_rets ** 2)
            else:
                sum_sq_ret = 0.0

            if hour not in hourly_bars:
                hourly_bars[hour] = {
                    'Open': mid_prices[0],
                    'High': np.max(mid_prices),
                    'Low': np.min(mid_prices),
                    'Close': mid_prices[-1],
                    'Tick_Count': len(mid_prices),
                    'Spread_Sum': np.sum(spreads),
                    'Max_Spread': np.max(spreads),
                    'Sum_Sq_Returns': sum_sq_ret
                }
            else:
                bar = hourly_bars[hour]
                # High / Low acumulados
                bar['High'] = max(bar['High'], np.max(mid_prices))
                bar['Low'] = min(bar['Low'], np.min(mid_prices))
                bar['Close'] = mid_prices[-1]  # Se actualiza con el último precio
                bar['Tick_Count'] += len(mid_prices)
                bar['Spread_Sum'] += np.sum(spreads)
                bar['Max_Spread'] = max(bar['Max_Spread'], np.max(spreads))
                bar['Sum_Sq_Returns'] += sum_sq_ret

        elapsed = time.time() - start_time
        ticks_per_sec = total_ticks / elapsed if elapsed > 0 else 0
        print(f"Chunk #{chunk_count:03d} | Ticks procesados: {total_ticks:11,d} | Horas acumuladas: {len(hourly_bars):6,d} | Velocidad: {ticks_per_sec:,.0f} ticks/s", end='\r')

        if max_chunks and chunk_count >= max_chunks:
            print(f"\nAlcanzado límite de prueba: {max_chunks} chunks.")
            break

    print(f"\n\nConsolidando y calculando métricas finales...")
    
    # Convertir diccionario a DataFrame
    records = []
    for hour in sorted(hourly_bars.keys()):
        b = hourly_bars[hour]
        ticks = b['Tick_Count']
        avg_spread = b['Spread_Sum'] / ticks if ticks > 0 else 0.0
        # Intrabar Realized Volatility anualizada o en pips
        micro_rv = np.sqrt(b['Sum_Sq_Returns'])
        
        records.append({
            'Datetime': hour,
            'Open': b['Open'],
            'High': b['High'],
            'Low': b['Low'],
            'Close': b['Close'],
            'Tick_Count': ticks,
            'Avg_Spread': avg_spread,
            'Max_Spread': b['Max_Spread'],
            'Micro_RV': micro_rv
        })
        
    df_h1 = pd.DataFrame(records)
    df_h1.to_csv(OUTPUT_FILE, index=False)
    
    total_time = time.time() - start_time
    file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    
    print("================================================================================")
    print(f"PROCESAMIENTO COMPLETADO EXITOSAMENTE en {total_time:.1f} segundos")
    print(f"Total Ticks Procesados: {total_ticks:,}")
    print(f"Total Velas H1 Creadas: {len(df_h1):,}")
    print(f"Rango Temporal:         {df_h1['Datetime'].iloc[0]} -> {df_h1['Datetime'].iloc[-1]}")
    print(f"Archivo Final:          {OUTPUT_FILE} ({file_size_mb:.2f} MB)")
    print("================================================================================")

if __name__ == '__main__':
    # Si se pasa un argumento, se puede limitar el número de chunks para test rápido
    chunks_limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    process_ticks_to_h1(chunks_limit)
