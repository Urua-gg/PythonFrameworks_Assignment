
# CORD-19 Dataset Analysis 
# Author: George Urua Andrew

# --- PART 1: Data Loading and Basic Exploration ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Step 1: Load dataset
file_path = r"C:\Users\Admin\OneDrive\Documents\MyPythonprojects\Covid_dataset_Sheet1.csv"
df = pd.read_csv(file_path)

print(" Dataset loaded successfully!\n")

# Step 2: Display first few rows
print("First 10 rows of the dataset:")
print(df.head(10))

# Step 3: Display structure
print("\n--- Dataset Info ---")
df.info()

# Step 4: Dimensions
print("\nShape (rows, columns):", df.shape)

# Step 5: Data types
print("\nData types per column:")
print(df.dtypes)

# Step 6: Missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Step 7: Summary stats
print("\n--- Summary Statistics (Numerical Columns) ---")
print(df.describe())

# --- PART 2: Data Cleaning and Preparation ---
print("\n=== DATA CLEANING & PREPARATION ===")

# Step 1: Identify missing values
missing_values = df.isnull().sum().sort_values(ascending=False)
print("\nMissing values (descending):")
print(missing_values)

# Step 2: Clean missing data
df_cleaned = df.dropna(how='all')  # drop rows entirely empty
print(f"\nRows before cleaning: {df.shape[0]}")
print(f"Rows after cleaning: {df_cleaned.shape[0]}")

# Step 3: Convert date columns
for col in df_cleaned.columns:
    if 'date' in col.lower() or 'time' in col.lower() or 'updated' in col.lower():
        df_cleaned[col] = pd.to_datetime(df_cleaned[col], errors='coerce')

# Step 4: Extract year from 'last_updated'
if 'last_updated' in df_cleaned.columns:
    df_cleaned['year'] = df_cleaned['last_updated'].dt.year

# Step 5: Example derived column (title word count)
if 'paper_title' in df_cleaned.columns:
    df_cleaned['title_word_count'] = df_cleaned['paper_title'].astype(str).apply(lambda x: len(x.split()))

# Step 6: Save cleaned dataset
cleaned_path = r"C:\Users\Admin\OneDrive\Documents\MyPythonprojects\Covid_dataset_cleaned.csv"
df_cleaned.to_csv(cleaned_path, index=False)
print(f"\n Cleaned dataset saved to: {cleaned_path}")

# --- PART 3: Data Analysis & Visualization ---
print("\n=== DATA ANALYSIS & VISUALIZATION ===")

#  Papers by year
if 'year' in df_cleaned.columns:
    papers_by_year = df_cleaned['year'].value_counts().sort_index()
    print("\n--- Papers by Year ---")
    print(papers_by_year)

    plt.figure(figsize=(8, 5))
    sns.lineplot(x=papers_by_year.index, y=papers_by_year.values, marker='o')
    plt.title("Number of Publications Over Time")
    plt.xlabel("Year")
    plt.ylabel("Number of Papers")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

#  Top publishing organizations
if 'source_organization' in df_cleaned.columns:
    top_sources = df_cleaned['source_organization'].dropna().value_counts().head(10)
    print("\n--- Top 10 Source Organizations ---")
    print(top_sources)

    plt.figure(figsize=(10, 5))
    sns.barplot(x=top_sources.values, y=top_sources.index, palette="viridis")
    plt.title("Top 10 Source Organizations")
    plt.xlabel("Number of Papers")
    plt.ylabel("Source Organization")
    plt.tight_layout()
    plt.show()

# Word Cloud for paper titles)
try:
    if 'paper_title' in df_cleaned.columns:
        text_data = " ".join(df_cleaned['paper_title'].dropna().astype(str))
        if len(text_data.strip()) > 0:
            wordcloud = WordCloud(width=1000, height=600, background_color='white').generate(text_data)
            plt.figure(figsize=(10, 6))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis("off")
            plt.title("Most Frequent Words in Paper Titles")
            plt.show()
        else:
            print("No valid text found for word cloud generation.")
    else:
        print("'paper_title' column not found.")
except Exception as e:
    print(f"Word Cloud generation failed: {e}")

# 4 Distribution by source
if 'source_organization' in df_cleaned.columns:
    plt.figure(figsize=(8, 5))
    df_cleaned['source_organization'].value_counts().head(10).plot(
        kind='pie', autopct='%1.1f%%', startangle=90, ylabel='')
    plt.title("Distribution of Papers by Source Organization (Top 10)")
    plt.tight_layout()
    plt.show()

# --- SUMMARY SECTION ---
print("\n📊 ====== DATA SUMMARY INSIGHTS ======\n")

summary_lines = []  # store insights for file saving

if 'last_updated' in df_cleaned.columns:
    most_active_year = df_cleaned['last_updated'].dropna().astype(str).str[:4].value_counts().idxmax()
    insight = f" Most active dataset update year: {most_active_year}"
    print(insight)
    summary_lines.append(insight)

if 'source_organization' in df_cleaned.columns:
    top_source = df_cleaned['source_organization'].dropna().value_counts().idxmax()
    insight = f"Most frequent source organization: {top_source}"
    print(insight)
    summary_lines.append(insight)

if 'author_list' in df_cleaned.columns:
    most_common_author = df_cleaned['author_list'].dropna().value_counts().idxmax()
    insight = f" Most frequent author(s): {most_common_author}"
    print(insight)
    summary_lines.append(insight)

if 'paper_title' in df_cleaned.columns:
    avg_title_len = df_cleaned['paper_title'].dropna().apply(lambda x: len(str(x).split())).mean()
    insight = f"Average paper title length: {avg_title_len:.1f} words"
    print(insight)
    summary_lines.append(insight)

print("\n✅ Summary complete!\n")

# --- SAVE SUMMARY REPORT ---
summary_path = r"C:\Users\Admin\OneDrive\Documents\MyPythonprojects\Summary_Report.txt"
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("====== DATA SUMMARY INSIGHTS ======\n\n")
    f.writelines("\n".join(summary_lines))
    f.write("\n\n Summary complete!\n")

print(f"Summary report saved to: {summary_path}")
