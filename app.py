import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os

# 1. Load and Prepare Data
@st.cache_data
def load_data():
    """
    Load the smaller CORD-19 metadata CSV file, clean data, and create new columns for analysis.
    """
    # Check if data folder exists
    data_path = "data/metadata_sample.csv"
    if not os.path.exists(data_path):
        st.error(f"{data_path} not found. Please make sure the file exists.")
        return pd.DataFrame()  # return empty DataFrame

    df = pd.read_csv(data_path, low_memory=False)
    
    # Convert date column
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    
    # Extract year
    df['year'] = df['publish_time'].dt.year
    
    # Word counts
    df['abstract_word_count'] = df['abstract'].astype(str).apply(lambda x: len(x.split()))
    df['title_word_count'] = df['title'].astype(str).apply(lambda x: len(x.split()))
    
    # Fill missing values
    df['journal'] = df['journal'].fillna("Unknown")
    df['authors'] = df['authors'].fillna("Unknown")
    df['source_x'] = df['source_x'].fillna("Unknown")
    
    # Drop rows without a valid year
    df = df.dropna(subset=['year'])
    df['year'] = df['year'].astype(int)
    
    return df

df = load_data()

if df.empty:
    st.stop()  # Stop app if no data

# 2. Streamlit Layout
st.title("CORD-19 Data Explorer")
st.write("Interactive exploration of COVID-19 research papers dataset")

# Sidebar filters
st.sidebar.header("Filters")
min_year, max_year = int(df['year'].min()), int(df['year'].max())
year_range = st.sidebar.slider("Select Year Range", min_year, max_year, (2019, 2021))

# Filter dataset by selected year range
filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

# 3. Visualizations

# Publications over time
st.subheader("Publications Over Time")
year_counts = filtered_df['year'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(10,5))
sns.barplot(x=year_counts.index, y=year_counts.values, ax=ax, color="skyblue")
ax.set_xlabel("Year")
ax.set_ylabel("Number of Publications")
ax.set_title("Number of Publications per Year")
plt.xticks(rotation=45)
st.pyplot(fig)

# Top Journals
st.subheader("Top 10 Journals")
top_journals = filtered_df['journal'].value_counts().head(10)
fig, ax = plt.subplots(figsize=(10,5))
sns.barplot(y=top_journals.index, x=top_journals.values, ax=ax, palette="viridis")
ax.set_xlabel("Number of Publications")
ax.set_ylabel("Journal")
ax.set_title("Top 10 Journals Publishing COVID-19 Papers")
st.pyplot(fig)

# Source Distribution
st.subheader("Source Distribution")
source_counts = filtered_df['source_x'].value_counts()
fig, ax = plt.subplots(figsize=(8,5))
sns.barplot(x=source_counts.index, y=source_counts.values, ax=ax, palette="magma")
ax.set_xlabel("Source")
ax.set_ylabel("Number of Publications")
ax.set_title("Distribution of Papers by Source")
st.pyplot(fig)

# Word Cloud of Paper Titles
st.subheader("Word Cloud of Paper Titles")
text = " ".join(title for title in filtered_df['title'].astype(str))
wordcloud = WordCloud(width=800, height=400, background_color="white", colormap="plasma").generate(text)
fig, ax = plt.subplots(figsize=(12,6))
ax.imshow(wordcloud, interpolation="bilinear")
ax.axis("off")
st.pyplot(fig)

# 4. Show Sample Data
st.subheader("Sample Data")
st.write(filtered_df[['title','publish_time','journal','source_x','authors']].sample(5))



