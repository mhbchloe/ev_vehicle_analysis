"""
诊断脚本：揭示"激进驾驶"的具体定义（修复版）
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

print("="*70)
print("🔍 Diagnosing: How is 'Aggressive Driving' Defined?")
print("="*70)

input_dir = "./analysis_complete_vehicles/results/"
output_dir = "./coupling_analysis/results/"
os.makedirs(output_dir, exist_ok=True)

# 加载原始片段数据
df_segments = pd.read_csv(os.path.join(input_dir, 'segments_with_clusters_labeled.csv'))

print(f"\n📊 Total Segments: {len(df_segments):,}")

# ========== 分析各个cluster的特征 ==========
print(f"\n{'='*70}")
print("📊 CLUSTER CHARACTERISTIC ANALYSIS")
print("="*70)

key_features = [
    'power_mean',      # 平均功率（负值表示放电/驾驶）
    'speed_mean',      # 平均速度
    'acc_std',         # 加速度波动
    'acc_mean',        # 平均加速度
    'soc_drop',        # SOC下降量
    'duration_seconds' # 片段时长
]

print("\n🔢 Cluster Distribution:")
cluster_counts = df_segments['cluster'].value_counts().sort_index()
for cid, count in cluster_counts.items():
    label = df_segments[df_segments['cluster'] == cid]['cluster_label'].iloc[0]
    print(f"   Cluster {cid}: {count:6,} segments ({count/len(df_segments)*100:5.1f}%) - {label}")

# 按cluster统计特征
print(f"\n{'─'*70}")
for cluster_id in sorted(df_segments['cluster'].unique()):
    cluster_data = df_segments[df_segments['cluster'] == cluster_id]
    cluster_label = cluster_data['cluster_label'].iloc[0]
    
    print(f"\n✓ Cluster {cluster_id}: {cluster_label}")
    print(f"  ({len(cluster_data):,} segments, {len(cluster_data)/len(df_segments)*100:.1f}%)")
    print(f"  ┌─ Power (W):        {cluster_data['power_mean'].mean():8.2f} ± {cluster_data['power_mean'].std():6.2f}")
    print(f"  ├─ Speed (km/h):     {cluster_data['speed_mean'].mean():8.2f} ± {cluster_data['speed_mean'].std():6.2f}")
    print(f"  ├─ Acc Std (m/s²):   {cluster_data['acc_std'].mean():8.4f} ± {cluster_data['acc_std'].std():6.4f}")
    print(f"  ├─ Acc Mean (m/s²):  {cluster_data['acc_mean'].mean():8.4f} ± {cluster_data['acc_mean'].std():6.4f}")
    print(f"  ├─ SOC Drop (%):     {cluster_data['soc_drop'].mean():8.2f} ± {cluster_data['soc_drop'].std():6.2f}")
    print(f"  └─ Duration (min):   {cluster_data['duration_seconds'].mean()/60:8.1f} ± {cluster_data['duration_seconds'].std()/60:6.1f}")

# ========== 关键发现：激进cluster的特征 ==========
print(f"\n{'='*70}")
print("⚡ KEY INSIGHT: What is 'Aggressive Driving'?")
print("="*70)

# Cluster 2 is the largest (91.4%) and labeled "Urban Normal (Balanced)"
# But in your code, ratio_aggressive = cluster_counts.get(2, 0.0)
# This is CONFUSING because Cluster 2 is labeled "Balanced", not "Aggressive"!

print("\n⚠️ CRITICAL FINDING:")
print(f"   Your code treats Cluster 2 as 'AGGRESSIVE'")
print(f"   But Cluster 2 is labeled '{df_segments[df_segments['cluster']==2]['cluster_label'].iloc[0]}'")
print(f"   This is a MISMATCH!")

print(f"\n📊 Cluster 2 Characteristics (the one you call 'aggressive'):")
c2 = df_segments[df_segments['cluster'] == 2]
print(f"   - Power: {c2['power_mean'].mean():.2f} W (medium)")
print(f"   - Speed: {c2['speed_mean'].mean():.2f} km/h (medium)")
print(f"   - Acc Std: {c2['acc_std'].mean():.4f} m/s² (LOW - smooth!)")
print(f"   - Dominates: {len(c2)/len(df_segments)*100:.1f}% of all segments")

print(f"\n🚨 Problem: Cluster 2 is actually the MOST BALANCED/NORMAL cluster!")
print(f"   It has LOW acceleration volatility (acc_std = {c2['acc_std'].mean():.4f})")
print(f"   It has MEDIUM speed and power")
print(f"   It represents typical, smooth urban driving")

# ========== 比较聚类的真实特征 ==========
print(f"\n{'='*70}")
print("🔄 ACTUAL CLUSTER RANKING (by Aggressiveness)")
print("="*70)

cluster_rankings = []
for cluster_id in sorted(df_segments['cluster'].unique()):
    cluster_data = df_segments[df_segments['cluster'] == cluster_id]
    label = cluster_data['cluster_label'].iloc[0]
    
    # 计算"激进指数"：功率 + 速度 + 加速度波动
    power_idx = abs(cluster_data['power_mean'].mean())  # 绝对值，越大越耗电
    speed_idx = cluster_data['speed_mean'].mean()
    acc_idx = cluster_data['acc_std'].mean() * 100  # 加速度波动，越大越激进
    
    aggressiveness = power_idx + speed_idx + acc_idx
    
    cluster_rankings.append({
        'Cluster': cluster_id,
        'Label': label,
        'Power|W|': power_idx,
        'Speed km/h': speed_idx,
        'AccStd*100': acc_idx,
        'Aggressiveness Score': aggressiveness
    })

df_rankings = pd.DataFrame(cluster_rankings).sort_values('Aggressiveness Score', ascending=False)
print("\n" + df_rankings.to_string(index=False))

print(f"\n{'='*70}")
print("🎯 WHAT SHOULD "AGGRESSIVE DRIVING" REALLY BE?")
print("="*70)

print("""
Based on the data:

Cluster 0: Urban Normal (Balanced) - 0.1% of segments
   → Power: -9.71W (low discharge)
   → Speed: 33.69 km/h (low-medium)
   → Acc Std: 2.26 m/s² (HIGH - volatile!)
   → Very small sample, unusual driving

Cluster 1: Urban Normal (Balanced) - 3.9% of segments
   → Power: -15.05W (HIGHEST discharge - most intense!)
   → Speed: 22.67 km/h (LOW speed)
   → Acc Std: 0.22 m/s² (very smooth)
   → Slow, smooth, but energy-intensive driving
   → Possible congested traffic or regenerative braking

Cluster 2: Urban Normal (Balanced) - 91.4% of segments ← MAJORITY
   → Power: -9.28W (medium discharge)
   → Speed: 39.11 km/h (medium)
   → Acc Std: 0.33 m/s² (smooth)
   → Most typical, normal urban driving
   → This is what you call "aggressive" but it's actually AVERAGE!

Cluster 3: Highway Steady (Efficient) - 4.6% of segments
   → Power: -11.59W (medium-high discharge)
   → Speed: 52.33 km/h (HIGHEST speed - highway!)
   → Acc Std: 0.31 m/s² (smooth)
   → High-speed, steady highway driving

========================================
⚠️ THE PROBLEM:
========================================

Your "ratio_aggressive" = cluster_counts.get(2, 0.0)
But Cluster 2 is:
   - The MAJORITY of segments (91.4%)
   - Actually BALANCED/NORMAL
   - NOT particularly aggressive

This explains why your analysis showed:
   - High ratio_aggressive → LATE charging (not early)
   - Because "aggressive" users are really just AVERAGE users
   - They drive the most, so they naturally have more trips
   - And they charge less frequently (not because they're aggressive,
     but because they're the majority!)

========================================
RECOMMENDATION:
========================================

You need to CLARIFY what "aggressive" means:

Option A: Use Cluster 0 as "Aggressive"
   - Has highest acceleration volatility (acc_std = 2.26)
   - But only 0.1% of data (too small)

Option B: Use Cluster 1 as "Aggressive"  
   - Has highest power consumption (-15.05W)
   - But it's actually LOW speed + high discharge (unusual pattern)
   - 3.9% of data

Option C: Reframe as "Driving Patterns", not "Aggressive"
   - Cluster 0: Volatile/Erratic driving
   - Cluster 1: Intense urban (high discharge, low speed)
   - Cluster 2: Normal/Balanced driving (MAJORITY)
   - Cluster 3: Highway steady driving

Option D: Don't use cluster 2's label directly
   - Instead, define "aggressive" based on PHYSICAL thresholds
   - E.g.: acc_std > 0.5 m/s² = Aggressive
   - Or: power > -12W = Aggressive
   - Or: speed > 50 km/h = Aggressive
""")

# ========== 可视化 ==========
print(f"\n📈 Generating comparison plots...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

features_to_plot = ['power_mean', 'speed_mean', 'acc_std', 'soc_drop', 'duration_seconds', 'acc_mean']

for idx, feat in enumerate(features_to_plot):
    ax = axes[idx]
    
    sns.boxplot(data=df_segments, x='cluster', y=feat, ax=ax, palette='Set2')
    ax.set_title(f'{feat} by Cluster\n(What defines each cluster?)', fontweight='bold', fontsize=11)
    ax.set_xlabel('Cluster ID', fontweight='bold')
    ax.set_ylabel(feat, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')

plt.suptitle('Cluster Characteristics: Which is Really "Aggressive"?', 
             fontsize=15, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'cluster_characteristics.png'), dpi=300, bbox_inches='tight')
print("   ✅ Saved: cluster_characteristics.png")
plt.close()

print(f"\n✅ Diagnosis Complete!")