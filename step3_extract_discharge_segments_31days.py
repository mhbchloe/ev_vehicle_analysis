"""
Step 3: Extract Discharge Segments (3% SOC Drop) - 31-Day Optimized Version
从31天完整数据车辆中提取放电片段（每下降3%作为一个片段）
内存优化版本：增量写入CSV，不保留sequence_data，减少chunk大小，显式垃圾回收
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
from collections import defaultdict
import os
import gc
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

os.makedirs('./analysis_complete_vehicles/results', exist_ok=True)

print("="*70)
print("🔋 Extract Discharge Segments (3% SOC Drop) - 31-Day Optimized")
print("="*70)

# ============ 1. 加载完整车辆列表 ============
print("\n📂 Loading complete vehicle list...")

df_coverage = pd.read_csv('./analysis_complete_vehicles/results/vehicle_coverage_31days.csv')
complete_vehicle_ids = set(df_coverage[df_coverage['total_days'] == 31]['vehicle_id'].tolist())

print(f"✅ Complete 31-day vehicles: {len(complete_vehicle_ids):,}")

del df_coverage
gc.collect()

# ============ 2. 从31天GPS数据提取放电片段 ============
print(f"\n{'='*70}")
print(f"📊 Extracting Discharge Segments from 31-Day GPS Data")
print(f"{'='*70}")

csv_files = [
    '20250701.csv', '20250702.csv', '20250703.csv', '20250704.csv',
    '20250705.csv', '20250706.csv', '20250707.csv', '20250708.csv',
    '20250709.csv', '20250710.csv', '20250711.csv', '20250712.csv',
    '20250713.csv', '20250714.csv', '20250715.csv', '20250716.csv',
    '20250717.csv', '20250718.csv', '20250719.csv', '20250720.csv',
    '20250721.csv', '20250722.csv', '20250723.csv', '20250724.csv',
    '20250725.csv', '20250726.csv', '20250727.csv', '20250728.csv',
    '20250729.csv', '20250730.csv', '20250731.csv'
]

segment_csv_path = './analysis_complete_vehicles/results/discharge_segments_3pct_basic.csv'
segment_id = 0
first_write = True
total_files = len(csv_files)

for file_idx, csv_file in enumerate(csv_files, 1):
    print(f"\n[{file_idx}/{total_files}] Processing {csv_file}...")

    try:
        # 分块读取，chunk大小从1M降至500K
        reader = pd.read_csv(
            csv_file,
            chunksize=500_000,
            usecols=[
                'vehicle_id', 'time', 'datetime',
                'soc', 'v', 'i', 'power',
                'spd', 'acc', 'lat', 'lon',
                'is_charging'
            ],
            on_bad_lines='skip'
        )
    except FileNotFoundError:
        print(f"   ⚠️  File not found: {csv_file}, skipping.")
        continue

    for chunk in reader:
        # 只保留完整车辆
        chunk = chunk[chunk['vehicle_id'].isin(complete_vehicle_ids)]

        if chunk.empty:
            del chunk
            gc.collect()
            continue

        vehicle_data = defaultdict(list)
        for vehicle_id, group in chunk.groupby('vehicle_id'):
            vehicle_data[vehicle_id].append(group)

        del chunk
        gc.collect()

        print(f"   Processing {len(vehicle_data):,} vehicles in chunk...")

        segments_batch = []

        for vehicle_id, groups in tqdm(vehicle_data.items(), desc=f"  {csv_file}", leave=False):
            df_vehicle = pd.concat(groups, ignore_index=True).sort_values('time').reset_index(drop=True)

            if len(df_vehicle) < 10:
                del df_vehicle
                continue

            # ============ 数据清洗 ============
            # 1. 移除充电期间的数据
            df_vehicle = df_vehicle[df_vehicle['is_charging'] == 0].copy()

            if len(df_vehicle) < 10:
                del df_vehicle
                continue

            # 2. 计算航向 (heading)
            df_vehicle['lat_diff'] = df_vehicle['lat'].diff()
            df_vehicle['lon_diff'] = df_vehicle['lon'].diff()

            df_vehicle['heading'] = np.degrees(
                np.arctan2(df_vehicle['lon_diff'], df_vehicle['lat_diff'])
            ) % 360

            df_vehicle['heading'] = df_vehicle['heading'].bfill()

            # 3. 计算SOC差值
            df_vehicle['soc_diff'] = df_vehicle['soc'].diff()
            df_vehicle['time_diff'] = df_vehicle['time'].diff()

            # 4. 数据清洗 - 移除异常值
            df_vehicle = df_vehicle[
                (df_vehicle['soc'] >= 0) & (df_vehicle['soc'] <= 100) &
                (df_vehicle['spd'] >= 0) & (df_vehicle['spd'] <= 200) &
                (df_vehicle['acc'].abs() <= 10) &
                (df_vehicle['v'] > 0) & (df_vehicle['v'] < 500) &
                (df_vehicle['power'].abs() < 300)
            ].copy()

            if len(df_vehicle) < 10:
                del df_vehicle
                continue

            # ============ 识别放电片段（SOC下降≥3%） ============
            current_segment = []
            soc_start = None

            for _, row in df_vehicle.iterrows():
                if soc_start is None:
                    soc_start = row['soc']
                    current_segment = [row]
                else:
                    soc_drop = soc_start - row['soc']

                    if soc_drop >= 3.0:
                        current_segment.append(row)

                        if len(current_segment) >= 10:
                            # 提取基础特征，不保留sequence_data
                            segments_batch.append({
                                'segment_id': segment_id,
                                'vehicle_id': vehicle_id,
                                'start_time': current_segment[0]['time'],
                                'end_time': current_segment[-1]['time'],
                                'duration_seconds': current_segment[-1]['time'] - current_segment[0]['time'],
                                'n_points': len(current_segment),

                                # SOC特征
                                'soc_start': current_segment[0]['soc'],
                                'soc_end': current_segment[-1]['soc'],
                                'soc_drop': current_segment[0]['soc'] - current_segment[-1]['soc'],

                                # 行为特征统计
                                'speed_mean': np.mean([p['spd'] for p in current_segment]),
                                'speed_std': np.std([p['spd'] for p in current_segment]),
                                'speed_max': np.max([p['spd'] for p in current_segment]),
                                'acc_mean': np.mean([p['acc'] for p in current_segment]),
                                'acc_std': np.std([p['acc'] for p in current_segment]),
                                'heading_mean': np.mean([p['heading'] for p in current_segment]),
                                'heading_std': np.std([p['heading'] for p in current_segment]),

                                # 能耗特征统计
                                'voltage_mean': np.mean([p['v'] for p in current_segment]),
                                'current_mean': np.mean([p['i'] for p in current_segment]),
                                'power_mean': np.mean([p['power'] for p in current_segment]),
                                'power_std': np.std([p['power'] for p in current_segment]),
                            })
                            segment_id += 1

                        # 重新开始新片段
                        soc_start = row['soc']
                        current_segment = [row]
                    else:
                        current_segment.append(row)

            del df_vehicle
            gc.collect()

        # 增量写入CSV（逐批次保存，不累积在内存中）
        if segments_batch:
            df_batch = pd.DataFrame(segments_batch)
            df_batch.to_csv(segment_csv_path, mode='a', header=first_write, index=False)
            first_write = False
            print(f"   ✅ Saved {len(segments_batch):,} segments to CSV")
            del df_batch

        del vehicle_data, segments_batch
        gc.collect()

print(f"\n✅ All discharge segments saved to: {segment_csv_path}")

# ============ 3. 统计摘要 ============
print(f"\n{'='*70}")
print(f"📊 Segment Statistics")
print(f"{'='*70}")

df_segments = pd.read_csv(segment_csv_path)

total_segments = len(df_segments)
unique_vehicles = df_segments['vehicle_id'].nunique()

print(f"\nTotal segments: {total_segments:,}")
print(f"Unique vehicles: {unique_vehicles:,}")
if unique_vehicles > 0:
    print(f"Avg segments per vehicle: {total_segments / unique_vehicles:.1f}")
else:
    print(f"Avg segments per vehicle: N/A (no vehicles found)")

print(f"\nSegment characteristics:")
print(f"   Avg duration: {df_segments['duration_seconds'].mean()/60:.1f} minutes")
print(f"   Avg points: {df_segments['n_points'].mean():.1f}")
print(f"   Avg SOC drop: {df_segments['soc_drop'].mean():.2f}%")
print(f"   Avg speed: {df_segments['speed_mean'].mean():.1f} km/h")

print(f"\n{'='*70}")
print(f"✅ Step 3 Complete!")
print(f"{'='*70}")
print(f"\n🚀 Next: Run step4_build_dual_channel_dataset_fixed.py")
