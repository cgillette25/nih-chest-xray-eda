import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ── Load Data ──────────────────────────────────────────────────────────────────
meta = pd.read_csv('data/Data_Entry_2017.csv')
bbox = pd.read_csv('data/BBox_List_2017.csv')

print("Meta columns:", meta.columns.tolist())
print("BBox columns:", bbox.columns.tolist())

# ── Initial Cleaning ───────────────────────────────────────────────────────────
meta = meta.drop(columns=[col for col in meta.columns if 'Unnamed' in col])
bbox = bbox.drop(columns=[col for col in bbox.columns if 'Unnamed' in col])

impossible = meta[meta['Patient Age'] > 120]
print(f"\nRemoving {len(impossible)} rows with impossible ages: {sorted(impossible['Patient Age'].unique())}")
meta = meta[meta['Patient Age'] <= 120]

print(f"Duplicate image IDs: {meta['Image Index'].duplicated().sum()}")
print(f"Total images: {len(meta)}")
print(f"Unique patients: {meta['Patient ID'].nunique()}")
multi_scan = meta.groupby('Patient ID').size()
print(f"Patients with multiple scans: {(multi_scan > 1).sum()}")
print(f"Max scans per patient: {multi_scan.max()}")

# ── Fig 1: Age Distribution ────────────────────────────────────────────────────
plt.figure(figsize=(10, 5))
meta['Patient Age'].value_counts().sort_index().plot(kind='line')
plt.title('Patient Age Distribution')
plt.xlabel('Age')
plt.ylabel('Number of Scans')
plt.tight_layout()
plt.savefig('fig1_age_distribution.png', dpi=150)
plt.close()
print("Saved fig1_age_distribution.png")

# ── Fig 2: Gender Distribution ─────────────────────────────────────────────────
plt.figure(figsize=(6, 5))
meta['Patient Gender'].value_counts().plot(kind='bar', color=['steelblue', 'salmon'])
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('fig2_gender_distribution.png', dpi=150)
plt.close()
print("Saved fig2_gender_distribution.png")

# ── View Position Analysis ─────────────────────────────────────────────────────
print("\nView Position Counts:")
print(meta['View Position'].value_counts())

meta['has_disease'] = meta['Finding Labels'].apply(lambda x: 0 if x == 'No Finding' else 1)
print(f"\nDisease rate by view:\n{meta.groupby('View Position')['has_disease'].mean()}")

meta['disease_list'] = meta['Finding Labels'].str.split('|')
meta_exploded = meta.explode('disease_list')

ap_pa_disease = meta_exploded.groupby(['disease_list', 'View Position']).size().unstack(fill_value=0)
ap_pa_disease.plot(kind='bar', figsize=(14, 6))
plt.title('Disease Count by View Position (AP vs PA)')
plt.xlabel('Disease')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('fig_ap_pa_disease.png', dpi=150)
plt.close()
print("Saved fig_ap_pa_disease.png")

# ── Fig 3: Aspect Ratio ────────────────────────────────────────────────────────
width_col = [c for c in meta.columns if 'Width' in c and 'Pixel' not in c][0]
height_col = [c for c in meta.columns if 'Height' in c and 'Pixel' not in c][0]
print(f"\nUsing width col: {width_col}, height col: {height_col}")

meta['aspect_ratio'] = meta[width_col] / meta[height_col]
plt.figure(figsize=(10, 5))
meta['aspect_ratio'].hist(bins=50, color='steelblue', edgecolor='black')
plt.title('Aspect Ratio Distribution')
plt.xlabel('Aspect Ratio (Width / Height)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('fig3_aspect_ratio.png', dpi=150)
plt.close()
print("Saved fig3_aspect_ratio.png")

# ── Disease Label Counts ───────────────────────────────────────────────────────
disease_counts = meta_exploded['disease_list'].value_counts()
print("\nDisease Label Counts:")
print(disease_counts)

plt.figure(figsize=(12, 6))
disease_counts.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Disease Label Frequency')
plt.xlabel('Disease')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('fig_disease_counts.png', dpi=150)
plt.close()
print("Saved fig_disease_counts.png")

# Labels per scan
meta['num_labels'] = meta['disease_list'].apply(len)
print("\nLabel count distribution:")
print(meta['num_labels'].value_counts().sort_index())

# ── Co-occurrence Heatmap ──────────────────────────────────────────────────────
all_diseases = [d for d in disease_counts.index if d != 'No Finding']
cooccur = pd.DataFrame(0, index=all_diseases, columns=all_diseases)

for labels in meta['disease_list']:
    diseases = [l for l in labels if l != 'No Finding']
    for d1 in diseases:
        for d2 in diseases:
            if d1 in cooccur.index and d2 in cooccur.columns:
                cooccur.loc[d1, d2] += 1

plt.figure(figsize=(12, 10))
sns.heatmap(cooccur, annot=True, fmt='d', cmap='Blues')
plt.title('Disease Co-occurrence Heatmap')
plt.tight_layout()
plt.savefig('fig_cooccurrence_heatmap.png', dpi=150)
plt.close()
print("Saved fig_cooccurrence_heatmap.png")

# ── Follow-up Distribution ─────────────────────────────────────────────────────
plt.figure(figsize=(10, 5))
meta['Follow-up #'].value_counts().sort_index().plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Follow-up Count Distribution')
plt.xlabel('Follow-up Number')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('fig_followup_distribution.png', dpi=150)
plt.close()
print("Saved fig_followup_distribution.png")

# ── Image Size Summary ─────────────────────────────────────────────────────────
print("\nImage size summary:")
print(meta[[width_col, height_col]].describe())

# ── Bounding Box Analysis ──────────────────────────────────────────────────────
print(f"\nTotal bounding boxes: {len(bbox)}")
print(f"Unique images with bbox: {bbox['Image Index'].nunique()}")
print(f"\nBboxes per disease:\n{bbox['Finding Label'].value_counts()}")

# Fig 4: BBox width and height distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
bbox['Bbox [x'].hist(bins=40, ax=axes[0], color='steelblue', edgecolor='black')
axes[0].set_title('Bounding Box Width Distribution')
axes[0].set_xlabel('Width (pixels)')
axes[0].set_ylabel('Count')

bbox['h]'].hist(bins=40, ax=axes[1], color='salmon', edgecolor='black')
axes[1].set_title('Bounding Box Height Distribution')
axes[1].set_xlabel('Height (pixels)')
plt.tight_layout()
plt.savefig('fig4_bbox_distribution.png', dpi=150)
plt.close()
print("Saved fig4_bbox_distribution.png")

print("\n✓ EDA Complete. All figures saved.")
