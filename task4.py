import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("task4_csv.csv")
df.dropna(inplace=True)
df['hour'] = pd.to_datetime(df['time'], format='%H:%M:%S', errors='coerce').dt.hour

sns.set_style("whitegrid")

# WEATHER ANALYSIS
plt.figure(figsize=(10,5))
sns.countplot(x='weather', data=df)
plt.xticks(rotation=45)
plt.title("Accidents by Weather")
plt.xlabel("Weather Condition")
plt.ylabel("Number of Accidents")
plt.show()

# ROAD CONDITION ANALYSIS
plt.figure(figsize=(10,5))
sns.countplot(x='road_condition', data=df)
plt.xticks(rotation=45)
plt.title("Road Condition vs Accidents")
plt.xlabel("Road Condition")
plt.ylabel("Number of Accidents")
plt.show()

# TIME OF DAY ANALYSIS
plt.figure(figsize=(10,5))
sns.histplot(df['hour'], bins=24, kde=True)
plt.title("Accidents by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Accident Count")
plt.show()

# SEVERITY ANALYSIS
plt.figure(figsize=(8,5))
sns.countplot(x='severity', data=df)
plt.title("Accident Severity Distribution")
plt.xlabel("Severity")
plt.ylabel("Count")
plt.show()

# TRAFFIC DENSITY ANALYSIS
plt.figure(figsize=(8,5))
sns.countplot(x='traffic_density', data=df)
plt.title("Traffic Density vs Accidents")
plt.xlabel("Traffic Density")
plt.ylabel("Count")
plt.show()

# ACCIDENT CAUSE ANALYSIS
plt.figure(figsize=(12,5))
sns.countplot(x='accident_cause', data=df)
plt.xticks(rotation=45)
plt.title("Main Causes of Accidents")
plt.xlabel("Cause")
plt.ylabel("Count")
plt.show()

# HOTSPOT VISUALIZATION
plt.figure(figsize=(10,7))
plt.scatter(df['longitude'], df['latitude'], alpha=0.3)
plt.title("Accident Hotspots")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()

# CORRELATION HEATMAP
numeric_cols = ['vehicles_involved', 'injuries', 'fatalities']

plt.figure(figsize=(8,5))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# SUMMARY INSIGHTS
print("\nSummary Insights:")
print("1. Most common weather condition:")
print(df['weather'].value_counts().head(1))

print("\n2. Most dangerous road condition:")
print(df['road_condition'].value_counts().head(1))

print("\n3. Peak accident hour:")
print(df['hour'].value_counts().head(1))

print("\n4. Most common accident severity:")
print(df['severity'].value_counts().head(1))

print("\n5. Most common accident cause:")
print(df['accident_cause'].value_counts().head(1))