"""
从原始7个CSV直接提取充电事件
利用 ch_s (充电状态) 字段精准识别充电行为
"""

import pandas as pd
import numpy as np
import os
import glob
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("⚡ Extracting Charging Events from Raw Data (ch_s-based)")
print("="*70)

# 加载所有原始CSV
raw_data_dir = "./"
csv_files = sorted(glob.glob(os.path.join(raw_data_dir, "2025070*.csv")))

print(f"\n📂 Found {len(csv_files)} raw data files")

# 充电状态定义
CHARGING_STATES = {
    1: '停车充电',
    2: '行驶充电',
    3: '未充电状态',
    4: '充电完成'
}

IS_CHARGING = [1, 2, 4]  # 1, 2, 4 都表示在充电或刚充完

charging_events = []

print("\n🔍 Processing raw data files...")

for csv_file in tqdm(csv_files, desc="Files"):
    df = pd.read_csv(csv_file)
    
    # 按车辆分组
    for vehicle_id, v_data in df.groupby('vehicle_id'):
        v_data = v_data.sort_values('time').reset_index(drop=True)
        
        # 检测 ch_s 的状态变化
        # 当 ch_s 从"未充电"(3)变为"充电"(1或2或4)时，就是充电开始
        # 当 ch_s 从"充电"变为"未充电"时，就是充电结束
        
        if 'ch_s' not in v_data.columns:
            continue
        
        v_data['ch_s'] = pd.to_numeric(v_data['ch_s'], errors='coerce')
        v_data = v_data.dropna(subset=['ch_s'])
        v_data['ch_s'] = v_data['ch_s'].astype(int)
        
        # 标记充电状态变化
        v_data['is_charging'] = v_data['ch_s'].isin(IS_CHARGING).astype(int)
        v_data['ch_transition'] = v_data['is_charging'].diff().fillna(0)
        
        # ch_transition == 1: 充电开始
        # ch_transition == -1: 充电结束
        
        charge_starts = v_data[v_data['ch_transition'] == 1].index
        charge_ends = v_data[v_data['ch_transition'] == -1].index
        
        # 配对充电开始和结束
        for start_idx in charge_starts:
            # 找这个 start 之后的第一个 end
            future_ends = charge_ends[charge_ends > start_idx]
            
            if len(future_ends) > 0:
                end_idx = future_ends[0]
                
                charge_segment = v_data.loc[start_idx:end_idx]
                
                if len(charge_segment) > 0:
                    start_row = charge_segment.iloc[0]
                    end_row = charge_segment.iloc[-1]
                    
                    soc_start = start_row['soc']
                    soc_end = end_row['soc']
                    soc_gain = soc_end - soc_start
                    
                    # 只保留有正收益的充电事件
                    if soc_gain > 0:
                        charging_events.append({
                            'charging_event_id': f"{vehicle_id}_{len(charging_events)}",
                            'vehicle_id': vehicle_id,
                            'start_time': int(start_row['time']),
                            'end_time': int(end_row['time']),
                            'soc_start': soc_start,
                            'soc_end': soc_end,
                            'soc_gain': soc_gain,
                            'duration_seconds': int(end_row['time'] - start_row['time']),
                            'ch_s_type': start_row['ch_s'],  # 1=停车充, 2=行驶充
                            'num_records': len(charge_segment)
                        })

df_charging_new = pd.DataFrame(charging_events)

print(f"\n{'='*70}")
print(f"✅ Extracted {len(df_charging_new):,} charging events from raw data")
print(f"{'='*70}")

print(f"\n📊 Charging Events Summary:")
print(f"   Total events: {len(df_charging_new):,}")
print(f"   Unique vehicles: {df_charging_new['vehicle_id'].nunique():,}")
print(f"   Events per vehicle (avg): {len(df_charging_new) / df_charging_new['vehicle_id'].nunique():.2f}")

print(f"\n⚡ Charging Type Distribution:")
for ch_type in [1, 2]:
    count = (df_charging_new['ch_s_type'] == ch_type).sum()
    print(f"   {CHARGING_STATES.get(ch_type, 'Unknown')}: {count:,} ({count/len(df_charging_new)*100:.1f}%)")

print(f"\n📈 SOC Gain Statistics:")
print(f"   Min: {df_charging_new['soc_gain'].min():.2f}%")
print(f"   Median: {df_charging_new['soc_gain'].median():.2f}%")
print(f"   Mean: {df_charging_new['soc_gain'].mean():.2f}%")
print(f"   Max: {df_charging_new['soc_gain'].max():.2f}%")

print(f"\n⏱️ Duration Statistics:")
print(f"   Min: {df_charging_new['duration_seconds'].min()/60:.1f} minutes")
print(f"   Median: {df_charging_new['duration_seconds'].median()/3600:.2f} hours")
print(f"   Mean: {df_charging_new['duration_seconds'].mean()/3600:.2f} hours")
print(f"   Max: {df_charging_new['duration_seconds'].max()/3600:.2f} hours")

print(f"\n🔍 Starting SOC Distribution:")
print(f"   Min: {df_charging_new['soc_start'].min():.1f}%")
print(f"   Median: {df_charging_new['soc_start'].median():.1f}%")
print(f"   Mean: {df_charging_new['soc_start'].mean():.1f}%")
print(f"   Max: {df_charging_new['soc_start'].max():.1f}%")

# 保存新的充电事件表
output_dir = "./coupling_analysis/results/"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, 'charging_events_raw_extracted.csv')
df_charging_new.to_csv(output_path, index=False)

print(f"\n💾 Saved to: {output_path}")

# 对比新旧数据
print(f"\n{'='*70}")
print(f"📊 Comparison: New vs Old Charging Events")
print(f"{'='*70}")

df_charging_old = pd.read_csv("./analysis_complete_vehicles/results/charging_events_rebuilt.csv")

print(f"\n   Old (rebuilt):")
print(f"      Total events: {len(df_charging_old):,}")
print(f"      Unique vehicles: {df_charging_old['vehicle_id'].nunique():,}")
print(f"      Avg SOC gain: {df_charging_old['soc_gain'].mean():.2f}%")
print(f"      Events with negative gain: {(df_charging_old['soc_gain'] <= 0).sum():,}")

print(f"\n   New (raw-based):")
print(f"      Total events: {len(df_charging_new):,}")
print(f"      Unique vehicles: {df_charging_new['vehicle_id'].nunique():,}")
print(f"      Avg SOC gain: {df_charging_new['soc_gain'].mean():.2f}%")
print(f"      Events with negative gain: {(df_charging_new['soc_gain'] <= 0).sum():,}")

print(f"\n✅ New charging events extracted successfully!")