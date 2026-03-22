"""
Step 12 (v2): Build Inter-Charge Trip Dataset (使用filtered充电事件)
基于高质量的充电事件（≥3% SOC增益 + ≥1分钟时长）
"""

import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🔗 Step 12 (v2): Building Inter-Charge Trip Dataset")
print("="*70)

input_dir = "./analysis_complete_vehicles/results/"
macro_dir = "./vehicle_clustering/results/"
output_dir = "./coupling_analysis/results/"

# 1. 加载数据
print("📂 Loading data...")

# 使用新提取的、经过过滤的充电事件
df_charging = pd.read_csv(os.path.join(output_dir, 'charging_events_raw_extracted_meaningful.csv'))
df_segments = pd.read_csv(os.path.join(input_dir, 'segments_with_clusters_labeled.csv'))
df_vehicles = pd.read_csv(os.path.join(macro_dir, 'vehicle_clustering_results_v3.csv'))

print(f"   ✅ Charging Events (meaningful): {len(df_charging):,}")
print(f"   ✅ Segments: {len(df_segments):,}")
print(f"   ✅ Vehicles: {len(df_vehicles):,}")

# 2. 时间戳转换函数
def parse_timestamp_ymdh(ts):
    """YYYYMMDDHHmmss → datetime"""
    ts_str = str(int(ts)).zfill(14)
    return pd.to_datetime(ts_str, format='%Y%m%d%H%M%S')

print("\n⏳ Converting timestamps...")
df_segments['start_dt'] = df_segments['start_time'].apply(parse_timestamp_ymdh)
df_charging['start_dt'] = df_charging['start_time'].apply(parse_timestamp_ymdh)

# 3. 提取Inter-Charge Trips
trips = []
vehicles = df_charging['vehicle_id'].unique()

print(f"\n🚗 Processing {len(vehicles):,} vehicles...")

for vid in tqdm(vehicles, desc="Extracting Trips"):
    v_charges = df_charging[df_charging['vehicle_id'] == vid].sort_values('start_dt').reset_index(drop=True)
    v_segs = df_segments[df_segments['vehicle_id'] == vid].sort_values('start_dt')
    
    if len(v_charges) == 0 or len(v_segs) == 0:
        continue
    
    earliest_seg_time = v_segs['start_dt'].min()
    
    # 遍历每一次充电事件
    for i in range(len(v_charges)):
        current_charge = v_charges.iloc[i]
        charge_start_time = current_charge['start_dt']
        
        # 确定行程起点
        if i == 0:
            trip_start_time = earliest_seg_time - pd.Timedelta(hours=2)
        else:
            trip_start_time = v_charges.iloc[i-1]['start_dt']
        
        # 截取这段时间内的所有 3% 放电片段
        inter_segs = v_segs[
            (v_segs['start_dt'] > trip_start_time) & 
            (v_segs['start_dt'] < charge_start_time)
        ]
        
        # 只要有至少1个片段，就算一个有效行程
        if len(inter_segs) >= 1:
            # ===== 计算行程基因 (微观片段组成) =====
            cluster_counts = inter_segs['cluster'].value_counts(normalize=True).to_dict()
            
            # ===== 计算累积状态 =====
            total_soc_drop = inter_segs['soc_drop'].sum()
            avg_power = inter_segs['power_mean'].mean()
            avg_speed = inter_segs['speed_mean'].mean()
            avg_acc_std = inter_segs['acc_std'].mean()
            duration_hrs = inter_segs['duration_seconds'].sum() / 3600.0
            
            # ===== 末端焦虑特征 =====
            end_segs = inter_segs.tail(3)
            end_power = end_segs['power_mean'].mean() if len(end_segs) > 0 else avg_power
            
            trip_data = {
                'trip_id': f"{vid}_trip_{i}",
                'vehicle_id': vid,
                'num_segments': len(inter_segs),
                
                # ===== 自变量 X1: 行程基因 (微观聚类整合) =====
                # Cluster 0: 温和驾驶, 1: 保守驾驶, 2: 激进驾驶, 3: 高速驾驶
                'ratio_moderate': cluster_counts.get(0, 0.0),
                'ratio_conservative': cluster_counts.get(1, 0.0),
                'ratio_aggressive': cluster_counts.get(2, 0.0),      # ⭐ 关键特征
                'ratio_highway': cluster_counts.get(3, 0.0),
                
                # ===== 自变量 X2: 累积状态 =====
                'trip_avg_power': avg_power,
                'trip_avg_speed': avg_speed,
                'trip_acc_std': avg_acc_std,
                'trip_total_soc_drop': total_soc_drop,
                'trip_duration_hrs': duration_hrs,
                'end_stage_power': end_power,
                
                # ===== 因变量 Y: 充电决策 =====
                'charge_trigger_soc': current_charge['soc_start'],    # 触发充电时的SOC
                'charge_gain_soc': current_charge['soc_gain'],        # 充电增量
                'charge_duration_hrs': current_charge['duration_seconds'] / 3600.0,
                'charging_type': current_charge['charge_type_name']   # 停车充电 vs 行驶充电
            }
            trips.append(trip_data)

df_trips = pd.DataFrame(trips)

if len(df_trips) > 0:
    # 拼入宏观车辆画像
    df_trips = df_trips.merge(
        df_vehicles[['vehicle_id', 'vehicle_type', 'cluster']], 
        on='vehicle_id', 
        how='inner'
    ).rename(columns={'cluster': 'vehicle_archetype_id'})
    
    # 保存结果
    output_path = os.path.join(output_dir, 'inter_charge_trips_v2.csv')
    df_trips.to_csv(output_path, index=False)
    
    print(f"\n{'='*70}")
    print(f"✅ Dataset Created Successfully!")
    print(f"{'='*70}")
    print(f"📊 Total Trips: {len(df_trips):,}")
    print(f"📊 Unique Vehicles: {df_trips['vehicle_id'].nunique():,}")
    print(f"📊 Avg Segments per Trip: {df_trips['num_segments'].mean():.1f}")
    print(f"📊 Avg Charge Trigger SOC: {df_trips['charge_trigger_soc'].mean():.1f}%")
    print(f"📊 Avg SOC Drop per Trip: {df_trips['trip_total_soc_drop'].mean():.1f}%")
    print(f"📊 Avg Charging Gain: {df_trips['charge_gain_soc'].mean():.1f}%")
    
    print(f"\n🚗 Vehicle Archetype Distribution:")
    for vtype in df_trips['vehicle_type'].unique():
        count = len(df_trips[df_trips['vehicle_type'] == vtype])
        print(f"   {vtype}: {count:,} trips ({count/len(df_trips)*100:.1f}%)")
    
    print(f"\n⚡ Charging Type Distribution:")
    for ctype in df_trips['charging_type'].unique():
        count = len(df_trips[df_trips['charging_type'] == ctype])
        print(f"   {ctype}: {count:,} trips ({count/len(df_trips)*100:.1f}%)")
    
    print(f"\n💾 Saved to: {output_path}")
else:
    print("\n❌ Error: No trips extracted!")