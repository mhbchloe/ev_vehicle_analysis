"""
对充电事件进行智能分层过滤
创建多个分析用数据集
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

print("="*70)
print("🔧 Intelligent Charging Event Filtering")
print("="*70)

output_dir = "./coupling_analysis/results/"
df_charging = pd.read_csv(os.path.join(output_dir, 'charging_events_raw_extracted.csv'))

# ===== 分析充电事件的特征 =====
print("\n📊 Analyzing charging event characteristics...")

# 1. 按SOC增益分类
df_charging['gain_category'] = pd.cut(df_charging['soc_gain'], 
                                       bins=[0, 1, 3, 5, 10, 100],
                                       labels=['1% (Impulse)', '1-3% (Micro)', '3-5% (Small)', '5-10% (Medium)', '10%+ (Full)'])

# 2. 按时长分类
df_charging['duration_category'] = pd.cut(df_charging['duration_seconds']/60,  # 转换为分钟
                                          bins=[0, 1, 5, 15, 60, 3600],
                                          labels=['<1min', '1-5min', '5-15min', '15-60min', '>1hour'])

# 3. 按充电类型分类
df_charging['charge_type_name'] = df_charging['ch_s_type'].map({
    1: '停车充电',
    2: '行驶充电'
})

print(f"\n1️⃣ SOC Gain Distribution:")
print(df_charging['gain_category'].value_counts().sort_index())

print(f"\n2️⃣ Duration Distribution:")
print(df_charging['duration_category'].value_counts().sort_index())

print(f"\n3️⃣ Charging Type Distribution:")
print(df_charging['charge_type_name'].value_counts())

# ===== 创建多个版本的数据集 =====
print(f"\n{'='*70}")
print("📋 Creating filtered datasets for different analyses...")
print(f"{'='*70}")

datasets = {}

# 版本 0: 全部数据
datasets['all'] = df_charging.copy()

# 版本 1: 去掉极短充电（<1分钟）- 这些可能是数据错误
datasets['no_instant'] = df_charging[df_charging['duration_seconds'] >= 60].copy()

# 版本 2: 只保留"有意义的充电"（≥3% SOC增益 + ≥1分钟）
datasets['meaningful'] = df_charging[
    (df_charging['soc_gain'] >= 3) & 
    (df_charging['duration_seconds'] >= 60)
].copy()

# 版本 3: 只保留"停车充电"（排除边开边充）
datasets['stationary_only'] = df_charging[df_charging['ch_s_type'] == 1].copy()

# 版本 4: 只保留"停车充电"且"有意义"
datasets['stationary_meaningful'] = df_charging[
    (df_charging['ch_s_type'] == 1) &
    (df_charging['soc_gain'] >= 3) & 
    (df_charging['duration_seconds'] >= 60)
].copy()

# 版本 5: 只保留"行驶充电"（无线充或快充）
datasets['driving_only'] = df_charging[df_charging['ch_s_type'] == 2].copy()

# 保存所有版本
print(f"\n💾 Saving datasets...")
for version_name, df in datasets.items():
    filename = f'charging_events_raw_extracted_{version_name}.csv'
    filepath = os.path.join(output_dir, filename)
    df.to_csv(filepath, index=False)
    print(f"   ✅ {filename}: {len(df):,} events")

# ===== 统计对比 =====
print(f"\n{'='*70}")
print("📊 Statistical Comparison of Different Datasets")
print(f"{'='*70}")

comparison_data = []
for version_name, df in datasets.items():
    comparison_data.append({
        'Version': version_name,
        'Events': len(df),
        'Vehicles': df['vehicle_id'].nunique(),
        'Avg SOC Gain': f"{df['soc_gain'].mean():.2f}%",
        'Median SOC Gain': f"{df['soc_gain'].median():.2f}%",
        'Avg Duration (h)': f"{df['duration_seconds'].mean()/3600:.2f}",
        'Avg Trigger SOC': f"{df['soc_start'].mean():.1f}%"
    })

df_comparison = pd.DataFrame(comparison_data)
print("\n" + df_comparison.to_string(index=False))

# ===== 可视化对比 =====
print(f"\n📈 Generating comparison visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# 1. 事件数量对比
ax = axes[0, 0]
versions = list(datasets.keys())
event_counts = [len(datasets[v]) for v in versions]
ax.bar(versions, event_counts, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F'])
ax.set_ylabel('Number of Events')
ax.set_title('Event Count by Dataset')
ax.set_xticklabels(versions, rotation=45, ha='right')
for i, v in enumerate(event_counts):
    ax.text(i, v, f'{v:,}', ha='center', va='bottom', fontweight='bold')
ax.grid(alpha=0.3, axis='y')

# 2. 涉及车辆数对比
ax = axes[0, 1]
vehicle_counts = [datasets[v]['vehicle_id'].nunique() for v in versions]
ax.bar(versions, vehicle_counts, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F'])
ax.set_ylabel('Number of Unique Vehicles')
ax.set_title('Vehicle Coverage by Dataset')
ax.set_xticklabels(versions, rotation=45, ha='right')
for i, v in enumerate(vehicle_counts):
    ax.text(i, v, f'{v:,}', ha='center', va='bottom', fontweight='bold')
ax.grid(alpha=0.3, axis='y')

# 3. 平均SOC增益对比
ax = axes[0, 2]
avg_gains = [datasets[v]['soc_gain'].mean() for v in versions]
ax.bar(versions, avg_gains, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F'])
ax.set_ylabel('Avg SOC Gain (%)')
ax.set_title('Average Charging Amount by Dataset')
ax.set_xticklabels(versions, rotation=45, ha='right')
for i, v in enumerate(avg_gains):
    ax.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
ax.grid(alpha=0.3, axis='y')

# 4. SOC增益分布（所有版本的盒图）
ax = axes[1, 0]
box_data = [datasets[v]['soc_gain'].values for v in versions]
bp = ax.boxplot(box_data, labels=versions, patch_artist=True)
for patch in bp['boxes']:
    patch.set_facecolor('#4ECDC4')
ax.set_ylabel('SOC Gain (%)')
ax.set_title('SOC Gain Distribution')
ax.set_xticklabels(versions, rotation=45, ha='right')
ax.grid(alpha=0.3, axis='y')

# 5. 充电时长分布（对数尺度）
ax = axes[1, 1]
duration_data = [datasets[v]['duration_seconds'].values / 3600 for v in versions]
bp = ax.boxplot(duration_data, labels=versions, patch_artist=True)
for patch in bp['boxes']:
    patch.set_facecolor('#45B7D1')
ax.set_ylabel('Duration (hours)')
ax.set_title('Charging Duration Distribution')
ax.set_yscale('log')
ax.set_xticklabels(versions, rotation=45, ha='right')
ax.grid(alpha=0.3, axis='y')

# 6. 触发SOC对比
ax = axes[1, 2]
trigger_socs = [datasets[v]['soc_start'].mean() for v in versions]
ax.bar(versions, trigger_socs, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F'])
ax.set_ylabel('Avg Trigger SOC (%)')
ax.set_title('Average Starting SOC by Dataset')
ax.set_xticklabels(versions, rotation=45, ha='right')
for i, v in enumerate(trigger_socs):
    ax.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
ax.grid(alpha=0.3, axis='y')

plt.suptitle('Charging Event Datasets Comparison', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'charging_datasets_comparison.png'), dpi=300, bbox_inches='tight')
print("   ✅ Saved: charging_datasets_comparison.png")
plt.close()

# ===== 建议 =====
print(f"\n{'='*70}")
print("📋 RECOMMENDATION FOR COUPLING ANALYSIS")
print(f"{'='*70}")
print(f"""
🎯 For your 3.3 Coupling Analysis, I recommend using:

  PRIMARY DATASET: 'meaningful' 
    - 包含: 充电增益 ≥ 3% AND 持续时间 ≥ 1分钟
    - 理由: 排除"冲动补电"噪音，保留有意义的充电决策
    - 样本量: {len(datasets['meaningful']):,} events
    - 车辆数: {datasets['meaningful']['vehicle_id'].nunique():,} vehicles
    
  ALTERNATIVE: 'stationary_meaningful'
    - 包含: 停车充电 + 增益 ≥ 3% + 时间 ≥ 1分钟
    - 理由: 专注"停下来充电"的行为，排除边开边充
    - 样本量: {len(datasets['stationary_meaningful']):,} events
    - 车辆数: {datasets['stationary_meaningful']['vehicle_id'].nunique():,} vehicles

✅ Use either of these in step12_build_trips.py for next analysis
""")

print("✅ Filtering complete!")