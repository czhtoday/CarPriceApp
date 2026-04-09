"""
Generate EDA visualizations for the CarPriceApp report.

Produces two figures:
  1. eda_overview.png   – 6-panel summary (price dist, mileage vs price,
                          age vs price, brand tiers, top makes, correlations)
  2. eda_mileage_vs_age.png – focused comparison backing up the
                              "mileage > age" insight

Usage:
    python generate_eda_plots.py
"""

import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

_DIR = Path(__file__).parent

# ── Palette (matches slide deck) ───────────────────────────────────────
CYAN   = "#06d6a0"
AMBER  = "#ffd166"
CORAL  = "#ef476f"
BLUE   = "#118ab2"
DARK   = "#0a0e17"
CARD   = "#111827"
MUTED  = "#8892a4"
TEXT   = "#e8edf5"

# ── Brand tier mapping (same as predict.py) ────────────────────────────
_brand_tier_map = {
    "Mercedes-Benz": "Luxury", "BMW": "Luxury", "Audi": "Luxury",
    "Lexus": "Luxury", "Porsche": "Luxury", "Jaguar": "Luxury",
    "Land Rover": "Luxury", "Cadillac": "Luxury", "Volvo": "Luxury",
    "Acura": "Luxury", "Infiniti": "Luxury", "Lincoln": "Luxury",
    "Maserati": "Luxury", "Bentley": "Luxury", "Tesla": "Luxury",
    "Alfa Romeo": "Luxury", "Hummer": "Luxury",
    "Toyota": "Mid", "Honda": "Mid", "Volkswagen": "Mid",
    "Subaru": "Mid", "Mazda": "Mid", "Hyundai": "Mid",
    "Kia": "Mid", "Buick": "Mid", "Mini": "Mid",
    "GMC": "Mid", "Chrysler": "Mid", "Nissan": "Mid",
    "Ram": "Mid", "Jeep": "Mid", "Dodge": "Mid",
    "Ford": "Mid", "Chevrolet": "Mid",
}

_variation_map = {
    "Chevy": "Chevrolet", "Cheverolet": "Chevrolet",
    "Volkswagon": "Volkswagen", "Mercedes": "Mercedes-Benz",
    "Infinity": "Infiniti", "Suburu": "Subaru",
    "Vw": "Volkswagen",
}

_KNOWN = {re.sub(r"[\s\-]+", " ", b.strip().lower()): b for b in _brand_tier_map}


def _normalize_brand(raw):
    if raw is None or pd.isna(raw):
        return "Other"
    s = re.sub(r"[\s\-]+", " ", str(raw).strip().lower())
    if s in _KNOWN:
        return _KNOWN[s]
    for kb_norm, kb_canon in _KNOWN.items():
        if len(kb_norm.split()) > 1 and s.startswith(kb_norm + " "):
            return kb_canon
    first = s.split()[0]
    for kb_norm, kb_canon in _KNOWN.items():
        if kb_norm == first:
            return kb_canon
    title = first.title()
    return _variation_map.get(title, title)


def _brand_tier(brand):
    canonical = _variation_map.get(brand, brand)
    return _brand_tier_map.get(canonical, "Economy")


# ── Load & clean (same filters as training) ────────────────────────────
print("Loading data...")
df = pd.read_csv(_DIR / "used_car_sales.csv")

df["pricesold"] = pd.to_numeric(df["pricesold"], errors="coerce")
df["Mileage"] = pd.to_numeric(df["Mileage"], errors="coerce")
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df["yearsold"] = pd.to_numeric(df["yearsold"], errors="coerce")
df["Car_Age"] = df["yearsold"] - df["Year"]

df = df[(df["Car_Age"] >= 0) & (df["Car_Age"].notna())]
df = df[df["pricesold"].between(1000, 150000)]
df = df[df["Mileage"].between(0, 300000)]
df = df[df["Year"].between(1980, 2025)]
df.dropna(subset=["pricesold", "Year", "Model", "Make"], inplace=True)

df["brand_clean"] = df["Make"].apply(_normalize_brand)
df["brand_tier"] = df["brand_clean"].apply(_brand_tier)
df["miles_per_year"] = df["Mileage"] / (df["Car_Age"] + 1)

print(f"Cleaned dataset: {len(df):,} rows")

# ── Style setup ────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": DARK,
    "axes.facecolor": CARD,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": "#1a1f2e",
    "grid.linewidth": 0.5,
    "font.family": "sans-serif",
    "font.size": 11,
})

def style_ax(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=13, fontweight="600", color=TEXT, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=MUTED)
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.3)
    for spine in ax.spines.values():
        spine.set_color((1, 1, 1, 0.08))


# ══════════════════════════════════════════════════════════════════════════
#  FIGURE 1: 6-PANEL EDA OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
print("Generating eda_overview.png...")
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle("Exploratory Data Analysis — US Used Car Sales",
             fontsize=18, fontweight="700", color=TEXT, y=0.98)

# ── Panel 1: Price Distribution ────────────────────────────────────────
ax = axes[0, 0]
prices = df["pricesold"].clip(upper=80000)
ax.hist(prices, bins=80, color=CYAN, alpha=0.75, edgecolor="none", density=True)

median_price = df["pricesold"].median()
mean_price = df["pricesold"].mean()
ax.axvline(median_price, color=AMBER, linewidth=2, linestyle="--", label=f"Median: ${median_price:,.0f}")
ax.axvline(mean_price, color=CORAL, linewidth=2, linestyle=":", label=f"Mean: ${mean_price:,.0f}")
ax.legend(fontsize=8.5, loc="upper right", framealpha=0.3, edgecolor="none",
          facecolor=CARD, labelcolor=TEXT)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
style_ax(ax, "Sale Price Distribution", "Price", "Density")

# ── Panel 2: Mileage vs Price ─────────────────────────────────────────
ax = axes[0, 1]
sample = df.sample(n=min(8000, len(df)), random_state=42)
scatter = ax.scatter(
    sample["Mileage"], sample["pricesold"],
    c=sample["pricesold"], cmap=LinearSegmentedColormap.from_list("cg", [BLUE, CYAN, AMBER]),
    s=6, alpha=0.35, edgecolors="none", rasterized=True,
)

# Trend line via binned medians
bins = pd.cut(df["Mileage"], bins=30)
trend = df.groupby(bins, observed=True)["pricesold"].median()
bin_centers = [(b.left + b.right) / 2 for b in trend.index]
ax.plot(bin_centers, trend.values, color=CORAL, linewidth=2.5, label="Median trend")

r_mileage = df["Mileage"].corr(df["pricesold"])
ax.text(0.97, 0.95, f"r = {r_mileage:.3f}", transform=ax.transAxes,
        fontsize=10, fontweight="600", color=CORAL, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=DARK, edgecolor=CORAL, alpha=0.8))
ax.legend(fontsize=8.5, loc="upper right", framealpha=0.3, edgecolor="none",
          facecolor=CARD, labelcolor=TEXT, bbox_to_anchor=(0.99, 0.88))
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}K"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
style_ax(ax, "Mileage vs Sale Price", "Mileage", "Sale Price")

# ── Panel 3: Car Age vs Price ─────────────────────────────────────────
ax = axes[0, 2]
sample2 = df.sample(n=min(8000, len(df)), random_state=99)
ax.scatter(
    sample2["Car_Age"], sample2["pricesold"],
    c=sample2["pricesold"], cmap=LinearSegmentedColormap.from_list("cg2", [BLUE, CYAN, AMBER]),
    s=6, alpha=0.35, edgecolors="none", rasterized=True,
)

bins_age = pd.cut(df["Car_Age"], bins=25)
trend_age = df.groupby(bins_age, observed=True)["pricesold"].median()
bin_centers_age = [(b.left + b.right) / 2 for b in trend_age.index]
ax.plot(bin_centers_age, trend_age.values, color=CORAL, linewidth=2.5, label="Median trend")

r_age = df["Car_Age"].corr(df["pricesold"])
ax.text(0.97, 0.95, f"r = {r_age:.3f}", transform=ax.transAxes,
        fontsize=10, fontweight="600", color=CORAL, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=DARK, edgecolor=CORAL, alpha=0.8))
ax.legend(fontsize=8.5, loc="upper right", framealpha=0.3, edgecolor="none",
          facecolor=CARD, labelcolor=TEXT, bbox_to_anchor=(0.99, 0.88))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
style_ax(ax, "Car Age vs Sale Price", "Car Age (years)", "Sale Price")

# ── Panel 4: Price by Brand Tier ──────────────────────────────────────
ax = axes[1, 0]
tier_order = ["Economy", "Mid", "Luxury"]
tier_colors = [BLUE, AMBER, CORAL]
tier_data = [df[df["brand_tier"] == t]["pricesold"].clip(upper=80000).values for t in tier_order]

vp = ax.violinplot(tier_data, positions=[1, 2, 3], showmedians=False, showextrema=False)
for body, color in zip(vp["bodies"], tier_colors):
    body.set_facecolor(color)
    body.set_alpha(0.35)
    body.set_edgecolor(color)
    body.set_linewidth(1)

bp = ax.boxplot(tier_data, positions=[1, 2, 3], widths=0.15, patch_artist=True,
                showfliers=False, zorder=3)
for patch, color in zip(bp["boxes"], tier_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
    patch.set_edgecolor("white")
    patch.set_linewidth(0.8)
for element in ["whiskers", "caps"]:
    for line in bp[element]:
        line.set_color(MUTED)
        line.set_linewidth(0.8)
for line in bp["medians"]:
    line.set_color("white")
    line.set_linewidth(1.5)

for i, (tier, color) in enumerate(zip(tier_order, tier_colors)):
    count = len(df[df["brand_tier"] == tier])
    median = df[df["brand_tier"] == tier]["pricesold"].median()
    ax.text(i + 1, -4500, f"n={count:,}\nmed=${median/1000:.1f}K",
            ha="center", va="top", fontsize=8, color=color, fontweight="500")

ax.set_xticks([1, 2, 3])
ax.set_xticklabels(tier_order, fontsize=10, fontweight="500")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
ax.set_ylim(-6000, 82000)
style_ax(ax, "Sale Price by Brand Tier", "", "Sale Price")

# ── Panel 5: Top 15 Makes ────────────────────────────────────────────
ax = axes[1, 1]
top_makes = df["brand_clean"].value_counts().head(15).sort_values()

colors_bar = []
for make in top_makes.index:
    tier = _brand_tier(make)
    if tier == "Luxury":
        colors_bar.append(CORAL)
    elif tier == "Mid":
        colors_bar.append(AMBER)
    else:
        colors_bar.append(BLUE)

bars = ax.barh(range(len(top_makes)), top_makes.values, color=colors_bar, alpha=0.85,
               edgecolor="none", height=0.7)
ax.set_yticks(range(len(top_makes)))
ax.set_yticklabels(top_makes.index, fontsize=9)

for bar, count in zip(bars, top_makes.values):
    ax.text(bar.get_width() + 150, bar.get_y() + bar.get_height() / 2,
            f"{count:,}", ha="left", va="center", fontsize=8, color=MUTED)

# Legend for tier colors
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=CORAL, alpha=0.85, label="Luxury"),
    Patch(facecolor=AMBER, alpha=0.85, label="Mid"),
    Patch(facecolor=BLUE, alpha=0.85, label="Economy"),
]
ax.legend(handles=legend_elements, fontsize=8, loc="lower right",
          framealpha=0.3, edgecolor="none", facecolor=CARD, labelcolor=TEXT)

style_ax(ax, "Top 15 Makes by Volume", "Number of Sales", "")

# ── Panel 6: Feature Correlations ─────────────────────────────────────
ax = axes[1, 2]
corr_cols = ["pricesold", "Mileage", "Car_Age", "miles_per_year"]
corr_labels = ["Price", "Mileage", "Car Age", "Miles/Year"]
corr_matrix = df[corr_cols].corr()

cmap_heatmap = LinearSegmentedColormap.from_list("hm", [CORAL, DARK, CYAN])
im = ax.imshow(corr_matrix.values, cmap=cmap_heatmap, vmin=-1, vmax=1, aspect="auto")

ax.set_xticks(range(len(corr_labels)))
ax.set_yticks(range(len(corr_labels)))
ax.set_xticklabels(corr_labels, fontsize=9, rotation=30, ha="right")
ax.set_yticklabels(corr_labels, fontsize=9)

for i in range(len(corr_labels)):
    for j in range(len(corr_labels)):
        val = corr_matrix.values[i, j]
        text_color = TEXT if abs(val) > 0.3 else MUTED
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=10, fontweight="600", color=text_color)

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=8, colors=MUTED)
cbar.outline.set_edgecolor((1, 1, 1, 0.08))
style_ax(ax, "Feature Correlations", "", "")
ax.grid(False)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(_DIR / "eda_overview.png", dpi=180, bbox_inches="tight",
            facecolor=DARK, edgecolor="none")
print("  Saved eda_overview.png")


# ══════════════════════════════════════════════════════════════════════════
#  FIGURE 2: MILEAGE vs AGE — KEY INSIGHT DEEP DIVE
# ══════════════════════════════════════════════════════════════════════════
print("Generating eda_mileage_vs_age.png...")
fig2, axes2 = plt.subplots(1, 3, figsize=(20, 6.5))
fig2.suptitle("Key Insight: Mileage Predicts Price Better Than Age",
              fontsize=16, fontweight="700", color=TEXT, y=1.0)

# ── Left: Mileage vs Price by tier ────────────────────────────────────
ax = axes2[0]
for tier, color in zip(["Luxury", "Mid", "Economy"], [CORAL, AMBER, BLUE]):
    sub = df[df["brand_tier"] == tier].sample(n=min(2000, len(df[df["brand_tier"] == tier])),
                                              random_state=42)
    ax.scatter(sub["Mileage"], sub["pricesold"], c=color, s=5, alpha=0.25,
               edgecolors="none", label=tier, rasterized=True)

# Overall trend
bins_m = pd.cut(df["Mileage"], bins=25)
trend_m = df.groupby(bins_m, observed=True)["pricesold"].median()
centers_m = [(b.left + b.right) / 2 for b in trend_m.index]
ax.plot(centers_m, trend_m.values, color="white", linewidth=2.5, zorder=5, label="Overall median")

ax.legend(fontsize=8.5, loc="upper right", framealpha=0.3, edgecolor="none",
          facecolor=CARD, labelcolor=TEXT)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}K"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
style_ax(ax, "Mileage vs Price (by Tier)", "Mileage", "Sale Price")

# ── Center: Age vs Price by tier (shows collectibles) ─────────────────
ax = axes2[1]
for tier, color in zip(["Luxury", "Mid", "Economy"], [CORAL, AMBER, BLUE]):
    sub = df[df["brand_tier"] == tier].sample(n=min(2000, len(df[df["brand_tier"] == tier])),
                                              random_state=42)
    ax.scatter(sub["Car_Age"], sub["pricesold"], c=color, s=5, alpha=0.25,
               edgecolors="none", label=tier, rasterized=True)

bins_a = pd.cut(df["Car_Age"], bins=25)
trend_a = df.groupby(bins_a, observed=True)["pricesold"].median()
centers_a = [(b.left + b.right) / 2 for b in trend_a.index]
ax.plot(centers_a, trend_a.values, color="white", linewidth=2.5, zorder=5, label="Overall median")

# Annotate the collectible uptick
old_cars = df[df["Car_Age"] >= 30]
if len(old_cars) > 50:
    median_old = old_cars["pricesold"].median()
    median_mid = df[(df["Car_Age"] >= 10) & (df["Car_Age"] <= 20)]["pricesold"].median()
    ax.annotate(
        f"Collectibles\nmedian ${median_old/1000:.0f}K",
        xy=(35, median_old), xytext=(28, median_old + 12000),
        fontsize=9, fontweight="600", color=AMBER,
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", facecolor=DARK, edgecolor=AMBER, alpha=0.85),
    )

ax.legend(fontsize=8.5, loc="upper right", framealpha=0.3, edgecolor="none",
          facecolor=CARD, labelcolor=TEXT)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
style_ax(ax, "Age vs Price (by Tier)", "Car Age (years)", "Sale Price")

# ── Right: Direct correlation comparison ──────────────────────────────
ax = axes2[2]

features = ["Mileage", "Car_Age", "miles_per_year"]
labels = ["Mileage", "Car Age", "Miles / Year"]
correlations = [df[f].corr(df["pricesold"]) for f in features]
abs_corr = [abs(c) for c in correlations]

bar_colors = [CYAN if c == max(abs_corr) else BLUE for c in abs_corr]
bars = ax.barh(range(len(labels)), abs_corr, color=bar_colors, alpha=0.85,
               edgecolor="none", height=0.55)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=11, fontweight="500")

for bar, corr, ac in zip(bars, correlations, abs_corr):
    sign = "−" if corr < 0 else "+"
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
            f"r = {sign}{ac:.3f}", ha="left", va="center",
            fontsize=11, fontweight="600", color=TEXT)

ax.set_xlim(0, max(abs_corr) * 1.35)
ax.invert_yaxis()
style_ax(ax, "Correlation with Sale Price", "|Pearson r|", "")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(_DIR / "eda_mileage_vs_age.png", dpi=180, bbox_inches="tight",
            facecolor=DARK, edgecolor="none")
print("  Saved eda_mileage_vs_age.png")

print("\nDone!")
