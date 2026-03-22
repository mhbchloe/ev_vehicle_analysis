"""
Step 8 v3: Advanced Features with Segment Clustering Integration
整合Segment级别聚类 + 车辆级别特征
核心思想：Segment聚类能反映驾驶行为模式，作为重要的区分维度
"""

import pandas as pd
import numpy as np
import pickle
import os
from tqdm import tqdm
from datetime import datetime

print("="*70)
print("🚀 Building Vehicle Features (Segment Clustering Integrated)")
print("="*70)

input_dir = "./analysis_complete_vehicles/results/"
output_dir = "./vehicle_clustering/results/"

os.makedirs(output_dir, exist_ok=True)

# 加载数据
df_segments = pd.read_csv(os.path.join(input_dir, 'segments_with_clusters_labeled.csv'))
df_events = pd.read_csv(os.path.join(input_dir, 'event_table_rebuilt.csv'))
df_charging = pd.read_csv(os.path.join(input_dir, 'charging_events_rebuilt.csv'))

print(f"✅ Segments: {len(df_segments):,}")
print(f"✅ Events: {len(df_events):,}")
print(f"✅ Charging events: {len(df_charging):,}")

# ========== Segment聚类的含义 ==========
# 从step7的结果看，4个segment类型分别代表：
# Cluster 0: Urban Normal (Balanced) - 适中城市驾驶
# Cluster 1: Urban Normal (Balanced) - 温和城市驾驶
# Cluster 2: Urban Normal (Balanced) - 高速城市驾驶
# Cluster 3: Highway Steady (Efficient) - 高速稳定驾驶

segment_cluster_info = {
    0: {'name': 'Moderate Urban', 'energy_level': 'medium'},
    1: {'name': 'Conservative Urban', 'energy_level': 'low'},
    2: {'name': 'Aggressive Urban', 'energy_level': 'high'},
    3: {'name': 'Highway Efficient', 'energy_level': 'medium'}
}

print(f"\n📊 Segment Cluster Types:")
for cluster_id, info in segment_cluster_info.items():
    count = (df_segments['cluster'] == cluster_id).sum()
    print(f"   Cluster {cluster_id}: {info['name']} ({count:,} segments)")

# ============ 车辆级别特征工程 ============
all_vehicles = sorted(df_segments['vehicle_id'].unique())
print(f"\n🚗 Processing {len(all_vehicles):,} vehicles...")

vehicle_features = {}

for vehicle_id in tqdm(all_vehicles, desc="Feature Engineering"):
    vehicle_segs = df_segments[df_segments['vehicle_id'] == vehicle_id]
    vehicle_events = df_events[df_events['vehicle_id'] == vehicle_id]
    vehicle_charging = df_charging[df_charging['vehicle_id'] == vehicle_id]
    
    if len(vehicle_segs) == 0:
        continue
    
    # ========== 1. Segment聚类分布特征（最关键！） ==========
    # 统计各个segment类型的占比
    seg_cluster_dist = vehicle_segs['cluster'].value_counts(normalize=True).to_dict()
    
    cluster_0_ratio = seg_cluster_dist.get(0, 0)  # Moderate Urban
    cluster_1_ratio = seg_cluster_dist.get(1, 0)  # Conservative Urban
    cluster_2_ratio = seg_cluster_dist.get(2, 0)  # Aggressive Urban
    cluster_3_ratio = seg_cluster_dist.get(3, 0)  # Highway Efficient
    
    # 主导驾驶模式
    if seg_cluster_dist:
        dominant_seg_cluster = max(seg_cluster_dist, key=seg_cluster_dist.get)
        dominant_seg_cluster_ratio = seg_cluster_dist[dominant_seg_cluster]
    else:
        dominant_seg_cluster = -1
        dominant_seg_cluster_ratio = 0
    
    # 聚类多样性（驾驶行为多样性）
    seg_cluster_entropy = -sum([v * np.log(v + 1e-10) for v in seg_cluster_dist.values() if v > 0])
    
    # 激进驾驶比例（Cluster 2占比高 = 激进）
    aggressive_driving_ratio = cluster_2_ratio
    
    # 保守驾驶比例（Cluster 1占比高 = 保守）
    conservative_driving_ratio = cluster_1_ratio
    
    # 高速驾驶比例（Cluster 3占比高 = 高速）
    highway_driving_ratio = cluster_3_ratio
    
    # ========== 2. Segment聚类加权的能耗特征 ==========
    # 不同聚类类型的平均能耗
    cluster_0_segs = vehicle_segs[vehicle_segs['cluster'] == 0]
    cluster_1_segs = vehicle_segs[vehicle_segs['cluster'] == 1]
    cluster_2_segs = vehicle_segs[vehicle_segs['cluster'] == 2]
    cluster_3_segs = vehicle_segs[vehicle_segs['cluster'] == 3]
    
    # 各类型平均功率
    cluster_0_avg_power = cluster_0_segs['power_mean'].mean() if len(cluster_0_segs) > 0 else 0
    cluster_1_avg_power = cluster_1_segs['power_mean'].mean() if len(cluster_1_segs) > 0 else 0
    cluster_2_avg_power = cluster_2_segs['power_mean'].mean() if len(cluster_2_segs) > 0 else 0
    cluster_3_avg_power = cluster_3_segs['power_mean'].mean() if len(cluster_3_segs) > 0 else 0
    
    # 总体加权平均功率
    weighted_power = (cluster_0_avg_power * cluster_0_ratio + 
                     cluster_1_avg_power * cluster_1_ratio + 
                     cluster_2_avg_power * cluster_2_ratio + 
                     cluster_3_avg_power * cluster_3_ratio)
    
    # 各类型平均速度
    cluster_0_avg_speed = cluster_0_segs['speed_mean'].mean() if len(cluster_0_segs) > 0 else 0
    cluster_1_avg_speed = cluster_1_segs['speed_mean'].mean() if len(cluster_1_segs) > 0 else 0
    cluster_2_avg_speed = cluster_2_segs['speed_mean'].mean() if len(cluster_2_segs) > 0 else 0
    cluster_3_avg_speed = cluster_3_segs['speed_mean'].mean() if len(cluster_3_segs) > 0 else 0
    
    # ========== 3. Segment聚类加权的SOC特征 ==========
    cluster_0_soc_drop = cluster_0_segs['soc_drop'].mean() if len(cluster_0_segs) > 0 else 0
    cluster_1_soc_drop = cluster_1_segs['soc_drop'].mean() if len(cluster_1_segs) > 0 else 0
    cluster_2_soc_drop = cluster_2_segs['soc_drop'].mean() if len(cluster_2_segs) > 0 else 0
    cluster_3_soc_drop = cluster_3_segs['soc_drop'].mean() if len(cluster_3_segs) > 0 else 0
    
    weighted_soc_drop = (cluster_0_soc_drop * cluster_0_ratio + 
                        cluster_1_soc_drop * cluster_1_ratio + 
                        cluster_2_soc_drop * cluster_2_ratio + 
                        cluster_3_soc_drop * cluster_3_ratio)
    
    # ========== 4. 整体驾驶特征 ==========
    overall_avg_power = vehicle_segs['power_mean'].mean()
    overall_avg_speed = vehicle_segs['speed_mean'].mean()
    overall_avg_acc_std = vehicle_segs['acc_std'].mean()
    overall_power_std = vehicle_segs['power_mean'].std()
    
    # 能耗强度
    energy_intensity = overall_avg_power / (overall_avg_speed + 0.1)
    
    # ========== 5. 高能耗段落比例 ==========
    high_power_segs = (vehicle_segs['power_mean'].abs() > vehicle_segs['power_mean'].abs().quantile(0.75)).sum()
    high_power_ratio = high_power_segs / len(vehicle_segs)
    
    # ========== 6. 充电特征 ==========
    if len(vehicle_charging) > 0:
        charging_freq = len(vehicle_charging) / 7
        avg_soc_before_charging = vehicle_charging['soc_start'].mean()
        avg_soc_gain = vehicle_charging['soc_gain'].mean()
        
        # 充电迫切度（低SOC充电的比例）
        low_soc_charging = (vehicle_charging['soc_start'] < 20).sum()
        charging_urgency = low_soc_charging / len(vehicle_charging)
    else:
        charging_freq = 0
        avg_soc_before_charging = 100
        avg_soc_gain = 0
        charging_urgency = 0
    
    # ========== 7. 放电风险特征 ==========
    if len(vehicle_events) > 0:
        # 低SOC运行比例
        low_soc_events = (vehicle_events['soc_start'] < 20).sum() if 'soc_start' in vehicle_events.columns else 0
        low_soc_ratio = low_soc_events / len(vehicle_events)
        
        # 深度放电比例
        deep_discharge_events = (vehicle_events['soc_drop'] > 10).sum() if 'soc_drop' in vehicle_events.columns else 0
        deep_discharge_ratio = deep_discharge_events / len(vehicle_events)
        
        # 使用频率
        usage_freq = len(vehicle_events) / 7
    else:
        low_soc_ratio = 0
        deep_discharge_ratio = 0
        usage_freq = 0
    
    # ========== 8. 时间特征 ==========
    if len(vehicle_events) > 0 and 'start_time' in vehicle_events.columns:
        try:
            vehicle_events_copy = vehicle_events.copy()
            vehicle_events_copy['datetime'] = pd.to_datetime(vehicle_events_copy['start_time'], unit='s', errors='coerce')
            vehicle_events_copy['hour'] = vehicle_events_copy['datetime'].dt.hour
            
            peak_ratio = (vehicle_events_copy['hour'].isin([9,10,11,14,15,16,19,20,21])).sum() / len(vehicle_events)
            night_ratio = (vehicle_events_copy['hour'].isin(list(range(20,24))+list(range(0,9)))).sum() / len(vehicle_events)
        except:
            peak_ratio = 0
            night_ratio = 0
    else:
        peak_ratio = 0
        night_ratio = 0
    
    # ========== 存储特征 ==========
    vehicle_features[vehicle_id] = {
        # ===== Segment聚类分布特征（最关键，8个） =====
        'cluster_0_ratio': cluster_0_ratio,
        'cluster_1_ratio': cluster_1_ratio,
        'cluster_2_ratio': cluster_2_ratio,
        'cluster_3_ratio': cluster_3_ratio,
        'dominant_seg_cluster': dominant_seg_cluster,
        'dominant_seg_cluster_ratio': dominant_seg_cluster_ratio,
        'seg_cluster_entropy': seg_cluster_entropy,
        'aggressive_driving_ratio': aggressive_driving_ratio,
        'conservative_driving_ratio': conservative_driving_ratio,
        'highway_driving_ratio': highway_driving_ratio,
        
        # ===== Segment聚类加权能耗特征（8个） =====
        'cluster_0_avg_power': cluster_0_avg_power,
        'cluster_1_avg_power': cluster_1_avg_power,
        'cluster_2_avg_power': cluster_2_avg_power,
        'cluster_3_avg_power': cluster_3_avg_power,
        'cluster_0_avg_speed': cluster_0_avg_speed,
        'cluster_1_avg_speed': cluster_1_avg_speed,
        'cluster_2_avg_speed': cluster_2_avg_speed,
        'cluster_3_avg_speed': cluster_3_avg_speed,
        'weighted_power': weighted_power,
        'weighted_soc_drop': weighted_soc_drop,
        
        # ===== Segment聚类加权SOC特征（4个） =====
        'cluster_0_soc_drop': cluster_0_soc_drop,
        'cluster_1_soc_drop': cluster_1_soc_drop,
        'cluster_2_soc_drop': cluster_2_soc_drop,
        'cluster_3_soc_drop': cluster_3_soc_drop,
        
        # ===== 整体驾驶特征（5个） =====
        'overall_avg_power': overall_avg_power,
        'overall_avg_speed': overall_avg_speed,
        'overall_avg_acc_std': overall_avg_acc_std,
        'overall_power_std': overall_power_std,
        'energy_intensity': energy_intensity,
        
        # ===== 高能耗特征（1个） =====
        'high_power_ratio': high_power_ratio,
        
        # ===== 充电特征（4个） =====
        'charging_freq': charging_freq,
        'avg_soc_before_charging': avg_soc_before_charging,
        'avg_soc_gain': avg_soc_gain,
        'charging_urgency': charging_urgency,
        
        # ===== 放电风险特征（3个） =====
        'low_soc_ratio': low_soc_ratio,
        'deep_discharge_ratio': deep_discharge_ratio,
        'usage_freq': usage_freq,
        
        # ===== 时间特征（2个） =====
        'peak_activity_ratio': peak_ratio,
        'night_activity_ratio': night_ratio,
        
        # 基础信息
        'n_segments': len(vehicle_segs),
        'n_events': len(vehicle_events),
        'n_charging': len(vehicle_charging),
    }

# 转为DataFrame
df_vehicle_features = pd.DataFrame(vehicle_features).T
df_vehicle_features['vehicle_id'] = df_vehicle_features.index
df_vehicle_features = df_vehicle_features.reset_index(drop=True)

print(f"\n✅ Extracted {len(df_vehicle_features):,} vehicles")
print(f"✅ Total features: {len(df_vehicle_features.columns) - 1}")

# ========== 特征分析 ==========
print(f"\n{'='*70}")
print(f"📊 Feature Statistics & Analysis")
print(f"{'='*70}")

feature_cols = [col for col in df_vehicle_features.columns if col != 'vehicle_id']

# 方差分析
feature_variance = df_vehicle_features[feature_cols].var().sort_values(ascending=False)

print(f"\n📈 Top 15 Most Differentiating Features:")
print(feature_variance.head(15))

print(f"\n📊 Feature Summary Statistics:")
print(df_vehicle_features[feature_cols].describe().round(3))

# ========== Segment聚类特征分析 ==========
print(f"\n{'='*70}")
print(f"📊 Segment Cluster Distribution Analysis")
print(f"{'='*70}")

seg_features = ['cluster_0_ratio', 'cluster_1_ratio', 'cluster_2_ratio', 'cluster_3_ratio']
print(f"\nSegment Cluster Ratios:")
print(df_vehicle_features[seg_features].describe().round(3))

# 查看是否有明显的车���聚集在某些segment类型
print(f"\n🎯 Vehicle Profiles by Dominant Segment Cluster:")
for cluster in range(4):
    vehicles_dominated = (df_vehicle_features[f'cluster_{cluster}_ratio'] > 0.5).sum()
    print(f"   Dominated by Cluster {cluster} ({segment_cluster_info[cluster]['name']}): {vehicles_dominated:,} vehicles")

# ========== 保存 ==========
df_vehicle_features.to_csv(os.path.join(output_dir, 'vehicle_advanced_features_v3.csv'), index=False)

import json
with open(os.path.join(output_dir, 'feature_metadata_v3.json'), 'w') as f:
    json.dump({
        'timestamp': datetime.now().isoformat(),
        'n_vehicles': len(df_vehicle_features),
        'n_features': len(feature_cols),
        'feature_groups': {
            'segment_clustering_distribution': 10,
            'segment_clustering_weighted_energy': 10,
            'segment_clustering_weighted_soc': 4,
            'overall_driving': 5,
            'high_power': 1,
            'charging': 4,
            'discharge_risk': 3,
            'time': 2
        },
        'top_features': feature_variance.head(15).to_dict(),
        'segment_cluster_info': segment_cluster_info
    }, f, indent=2, ensure_ascii=False)

print(f"\n✅ Saved: vehicle_advanced_features_v3.csv")
print(f"✅ Saved: feature_metadata_v3.json")

print(f"\n{'='*70}")
print(f"✅ Step 8 v3 Complete!")
print(f"{'='*70}")
print(f"\n📌 Key Features:")
print(f"   • Segment Cluster Distribution (10 features)")
print(f"   • Segment Cluster Weighted Energy (10 features)")
print(f"   • Segment Cluster Weighted SOC (4 features)")
print(f"   • Overall Driving Characteristics (5 features)")
print(f"   • Risk Features (3 features)")
print(f"   • Charging Features (4 features)")
print(f"   • Time Preferences (2 features)")
print(f"\n🚀 Next: python vehicle_clustering/step9_vehicle_clustering_v3.py")