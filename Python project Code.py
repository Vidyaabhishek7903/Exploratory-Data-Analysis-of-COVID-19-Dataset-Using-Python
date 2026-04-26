import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#Load Dataset
print("Loading the dataset...")
df = pd.read_csv(r"C:\Users\VIDYA ABHISHEK\Desktop\Python Project\cleaned_covid_data_5000rows.csv")
print("Dataset loaded successfully!\n")
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Set plot style
sns.set(style='whitegrid')
plt.rcParams["figure.figsize"] = (12, 6)
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Preview the dataset
print("Here's a preview of the data:")
print(df.head(), "\n")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Basic Info
print("Dataset Information:")
print(df.info(), "\n")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Missing Values
print("Checking for missing values...")
print(df.isnull().sum(), "\n")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Describe the dataset
print("Descriptive statistics:")
print(df.describe(), "\n")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# If 'species' column exists (optional class/category column)
if 'species' in df.columns:
    print("Unique value count in 'species' column:")
    print(df['species'].value_counts(), "\n")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Count plot of species
    print("Plotting count of each species...")
    sns.countplot(data=df, x='species', palette='Set2')
    plt.title("Count of Each Species")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Pair Plot
    print("Pair Plot to observe pairwise relationships:")
    sns.pairplot(df, hue='species')
    plt.suptitle('Pair Plot of Features by Species', y=1.02)
    plt.show()
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Violin Plot
    print("Violin plot to visualize distribution across species...")
    for col in df.select_dtypes(include='number').columns:
        sns.violinplot(data=df, x='species', y=col, palette='Pastel1')
        plt.title(f"Distribution of {col} by Species")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
else:
    print("No 'species' column found. Skipping related visualizations.\n")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Boxplot for numerical features
print("Boxplot for numerical columns to check for outliers:")
sns.boxplot(data=df.select_dtypes(include='number'), orient='h', palette='Set3')
plt.title("Boxplot of Numeric Features")
plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.tight_layout()
plt.show()
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Histograms
print("Histograms of numeric features:")
df.select_dtypes(include='number').hist(bins=20, figsize=(15, 10), color='skyblue', edgecolor='black')
plt.suptitle("Histogram of Numeric Features", fontsize=16)
plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.tight_layout()
plt.show()
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Correlation Heatmap
print("Correlation Heatmap of numerical features:")
corr = df.select_dtypes(include='number').corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.tight_layout()
plt.show()
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Distribution plots
print("Distribution plots for each numeric column:")
for col in df.select_dtypes(include='number').columns:
    sns.histplot(df[col], kde=True, bins=30, color='orchid')
    plt.title(f"Distribution of {col}")
    plt.xlabel("col")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45)
    plt.yticks(rotation=45)
    plt.tight_layout()
    plt.show()
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Remove 'species' column if exists
if 'species' in df.columns:
    df_cleaned = df.drop(columns='species')
    print("Cleaned Dataset (without 'species'):")
    print(df_cleaned.head())
else:
    df_cleaned = df
    print("'species' column not found. Dataset already clean.")

print("\nExploratory Data Analysis completed!")
