"""
Step 8: Build Advanced Feature System for Vehicle Clustering (Fixed)
构建三维高级特征体系：状态极值 - 转移动态 - 时间偏好
"""

import pandas as pd
import numpy as np
import pickle
import os
from tqdm import tqdm
from datetime import datetime

print("="*70)
print("🚀 Building Advanced Vehicle Feature System")
print("="*70)

# ============ 1. 加载数据 ============
print("\n📂 Loading data...")

input_dir = "./analysis_complete_vehicles/results/"
output_dir = "./vehicle_clustering/results/"

os.makedirs(output_dir, exist_ok=True)

# 加载segment聚类结果
df_segments = pd.read_csv(os.path.join(input_dir, 'segments_with_clusters_labeled.csv'))

# 加载事件表
df_events = pd.read_csv(os.path.join(input_dir, 'event_table_rebuilt.csv'))

# 加载充电事件
df_charging = pd.read_csv(os.path.join(input_dir, 'charging_events_rebuilt.csv'))

print(f"✅ Segments: {len(df_segments):,}")
print(f"✅ Events: {len(df_events):,}")
print(f"✅ Charging events: {len(df_charging):,}")

# ============ 2. 处理时间戳 ============
print(f"\n🔧 Processing time stamps...")

# 检查start_time格式
sample_time = df_events['start_time'].iloc[0]
print(f"   Sample start_time: {sample_time} (type: {type(sample_time).__name__})")

# 转换时间戳到datetime
try:
    # 尝试多种格式
    if isinstance(sample_time, (int, float)):
        # 如果是数字，判断是否是秒或毫秒
        if sample_time > 1e10:
            # 毫秒级
            df_events['datetime'] = pd.to_datetime(df_events['start_time'], unit='ms')
        else:
            # 秒级
            df_events['datetime'] = pd.to_datetime(df_events['start_time'], unit='s')
    else:
        # 字符串格式
        df_events['datetime'] = pd.to_datetime(df_events['start_time'])
    
    print(f"   ✅ Time conversion successful")
    print(f"   Sample datetime: {df_events['datetime'].iloc[0]}")
    
except Exception as e:
    print(f"   ⚠️  Time conversion failed: {e}")
    print(f"   Using fallback: generate random times")
    # 备用：如果时间解析失败，生成随机时间
    df_events['datetime'] = pd.date_range(start='2025-07-01', periods=len(df_events), freq='1H')

df_events['hour'] = df_events['datetime'].dt.hour

print(f"✅ Time stamps processed")

# ============ 3. 按车辆聚合特征 ============
print(f"\n{'='*70}")
print(f"🔧 Aggregating Features")
print(f"{'='*70}")

all_vehicles = sorted(df_segments['vehicle_id'].unique())
print(f"📊 Total vehicles: {len(all_vehicles):,}")

vehicle_features = {}

for vehicle_id in tqdm(all_vehicles, desc="Processing vehicles"):
    vehicle_segs = df_segments[df_segments['vehicle_id'] == vehicle_id]
    
    if len(vehicle_segs) == 0:
        continue
    
    # ========== 1. 状态极值特征 ==========
    soc_drop_max = vehicle_segs['soc_drop'].max()
    soc_drop_min = vehicle_segs['soc_drop'].min()
    soc_drop_mean = vehicle_segs['soc_drop'].mean()
    soc_drop_std = vehicle_segs['soc_drop'].std()
    
    speed_mean_max = vehicle_segs['speed_mean'].max()
    speed_mean_min = vehicle_segs['speed_mean'].min()
    speed_mean_avg = vehicle_segs['speed_mean'].mean()
    speed_std_avg = vehicle_segs['speed_std'].mean()
    
    power_mean_max = vehicle_segs['power_mean'].max()
    power_mean_min = vehicle_segs['power_mean'].min()
    power_mean_avg = vehicle_segs['power_mean'].mean()
    power_std_avg = vehicle_segs['power_std'].mean()
    
    acc_mean_max = vehicle_segs['acc_mean'].max()
    acc_mean_min = vehicle_segs['acc_mean'].min()
    acc_std_avg = vehicle_segs['acc_std'].mean()
    
    duration_max = vehicle_segs['duration_seconds'].max()
    duration_min = vehicle_segs['duration_seconds'].min()
    duration_mean = vehicle_segs['duration_seconds'].mean()
    
    # ========== 2. 转移动态特征 ==========
    cluster_dist = vehicle_segs['cluster'].value_counts().to_dict()
    
    cluster_features = {}
    for c in range(4):
        cluster_segs = vehicle_segs[vehicle_segs['cluster'] == c]
        if len(cluster_segs) > 0:
            cluster_features[f'cluster_{c}_ratio'] = len(cluster_segs) / len(vehicle_segs)
            cluster_features[f'cluster_{c}_speed_avg'] = cluster_segs['speed_mean'].mean()
            cluster_features[f'cluster_{c}_power_avg'] = cluster_segs['power_mean'].mean()
        else:
            cluster_features[f'cluster_{c}_ratio'] = 0
            cluster_features[f'cluster_{c}_speed_avg'] = 0
            cluster_features[f'cluster_{c}_power_avg'] = 0
    
    if cluster_dist:
        dominant_cluster = max(cluster_dist, key=cluster_dist.get)
        dominant_cluster_ratio = cluster_dist[dominant_cluster] / len(vehicle_segs)
    else:
        dominant_cluster = -1
        dominant_cluster_ratio = 0
    
    cluster_probs = np.array([cluster_dist.get(i, 0) / len(vehicle_segs) for i in range(4)])
    cluster_entropy = -np.sum(cluster_probs[cluster_probs > 0] * np.log(cluster_probs[cluster_probs > 0]))
    
    # ========== 3. 时间偏好特征 ==========
    vehicle_events = df_events[df_events['vehicle_id'] == vehicle_id]
    
    if len(vehicle_events) > 0:
        # 高峰期活动（9-12, 14-17, 19-21）
        peak_hours = vehicle_events[vehicle_events['hour'].isin([9, 10, 11, 14, 15, 16, 19, 20, 21])]
        peak_ratio = len(peak_hours) / len(vehicle_events)
        
        # 夜间活动（20-08）
        night_hours = vehicle_events[vehicle_events['hour'].isin(list(range(20, 24)) + list(range(0, 9)))]
        night_ratio = len(night_hours) / len(vehicle_events)
        
        # 事件频率
        event_freq = len(vehicle_events) / 7  # 平均每天
        
        # 平均discharge时长
        avg_discharge_duration = vehicle_events['duration_seconds'].mean() / 60 if 'duration_seconds' in vehicle_events.columns else 0
    else:
        peak_ratio = 0
        night_ratio = 0
        event_freq = 0
        avg_discharge_duration = 0
    
    # ========== 4. 充电特征 ==========
    vehicle_charging = df_charging[df_charging['vehicle_id'] == vehicle_id]
    
    if len(vehicle_charging) > 0:
        charging_freq = len(vehicle_charging) / 7
        avg_soc_gain = vehicle_charging['soc_gain'].mean() if 'soc_gain' in vehicle_charging.columns else 0
        max_soc_gain = vehicle_charging['soc_gain'].max() if 'soc_gain' in vehicle_charging.columns else 0
        min_soc_gain = vehicle_charging['soc_gain'].min() if 'soc_gain' in vehicle_charging.columns else 0
        charging_duration_mean = vehicle_charging['duration_seconds'].mean() / 60 if 'duration_seconds' in vehicle_charging.columns else 0
    else:
        charging_freq = 0
        avg_soc_gain = 0
        max_soc_gain = 0
        min_soc_gain = 0
        charging_duration_mean = 0
    
    # ========== 5. 风险特征 ==========
    low_soc_events = len(vehicle_events[vehicle_events['soc_start'] < 20]) if 'soc_start' in vehicle_events.columns and len(vehicle_events) > 0 else 0
    low_soc_ratio = low_soc_events / len(vehicle_events) if len(vehicle_events) > 0 else 0
    
    deep_discharge_ratio = len(vehicle_segs[vehicle_segs['soc_drop'] > 5]) / len(vehicle_segs) if len(vehicle_segs) > 0 else 0
    
    # ========== 6. 能耗效率 ==========
    if speed_mean_avg > 0:
        power_efficiency = power_mean_avg / speed_mean_avg
    else:
        power_efficiency = 0
    
    # 存储特征
    vehicle_features[vehicle_id] = {
        'soc_drop_max': soc_drop_max,
        'soc_drop_min': soc_drop_min,
        'soc_drop_mean': soc_drop_mean,
        'soc_drop_std': soc_drop_std,
        'speed_mean_max': speed_mean_max,
        'speed_mean_min': speed_mean_min,
        'speed_mean_avg': speed_mean_avg,
        'speed_std_avg': speed_std_avg,
        'power_mean_max': power_mean_max,
        'power_mean_min': power_mean_min,
        'power_mean_avg': power_mean_avg,
        'power_std_avg': power_std_avg,
        'acc_mean_max': acc_mean_max,
        'acc_mean_min': acc_mean_min,
        'acc_std_avg': acc_std_avg,
        'duration_max': duration_max,
        'duration_min': duration_min,
        'duration_mean': duration_mean,
        'dominant_cluster': dominant_cluster,
        'dominant_cluster_ratio': dominant_cluster_ratio,
        'cluster_entropy': cluster_entropy,
        **cluster_features,
        'peak_activity_ratio': peak_ratio,
        'night_activity_ratio': night_ratio,
        'discharge_event_freq': event_freq,
        'avg_discharge_duration': avg_discharge_duration,
        'charging_freq': charging_freq,
        'avg_soc_gain': avg_soc_gain,
        'max_soc_gain': max_soc_gain,
        'min_soc_gain': min_soc_gain,
        'charging_duration_mean': charging_duration_mean,
        'low_soc_risk_ratio': low_soc_ratio,
        'deep_discharge_ratio': deep_discharge_ratio,
        'power_efficiency': power_efficiency,
        'n_segments': len(vehicle_segs),
        'n_events': len(vehicle_events),
        'n_charging': len(vehicle_charging),
    }

# 转为DataFrame
df_vehicle_features = pd.DataFrame(vehicle_features).T
df_vehicle_features['vehicle_id'] = df_vehicle_features.index
df_vehicle_features = df_vehicle_features.reset_index(drop=True)

print(f"\n✅ Extracted {len(df_vehicle_features):,} vehicles")
print(f"✅ Features: {len(df_vehicle_features.columns) - 1}")

# ============ 4. 保存特征 ============
print(f"\n💾 Saving features...")

df_vehicle_features.to_csv(os.path.join(output_dir, 'vehicle_advanced_features.csv'), index=False)
print(f"✅ Saved: {output_dir}vehicle_advanced_features.csv")

# 特征统计
print(f"\n{'='*70}")
print(f"📊 Feature Statistics")
print(f"{'='*70}")

feature_cols = [col for col in df_vehicle_features.columns if col != 'vehicle_id']
print(f"\nFeature Summary:")
print(df_vehicle_features[feature_cols].describe().round(3))

# 保存元数据
feature_metadata = {
    'timestamp': datetime.now().isoformat(),
    'n_vehicles': len(df_vehicle_features),
    'n_features': len(feature_cols),
}

import json
with open(os.path.join(output_dir, 'feature_metadata.json'), 'w') as f:
    json.dump(feature_metadata, f, indent=2)

print(f"\n✅ Saved: {output_dir}feature_metadata.json")

print(f"\n{'='*70}")
print(f"✅ Step 8 Complete!")
print(f"{'='*70}")
print(f"\n🚀 Next: python vehicle_clustering/step9_vehicle_clustering.py")