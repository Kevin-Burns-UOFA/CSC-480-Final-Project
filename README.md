# Predicting Steam Game Player Value from Store Metadata and Community Tags

A machine learning project that predicts whether a Steam game will be a high-value success using store metadata, cleaned multilingual genres, one-hot encoded categories/community tags, and localization counts.

> [!IMPORTANT]
> **Dataset Required for Reproduction**
> The dataset (~1 GB) is not tracked in this Git repository due to file size limits. **You must download the dataset before running the code to reproduce the results reported below.**
> 1. Download the dataset from the **[Releases](../../releases)** section of this repository (or from the original [Kaggle Steam Games Dataset](https://www.kaggle.com/)).
> 2. Place the `.csv` file in the root directory of this project (or update the file path in the `pd.read_csv()` cell of the notebook).

---

## Project Overview

With tens of thousands of releases on Steam, identifying games that deliver strong value for their price is difficult. Using a dataset of over 150,000 Steam games (cleaned down to **72,910** games after removing missing review data, non-game software tags, and translating foreign genre labels), we formulate a binary classification task:

* **Player Value:**
  $$\text{player\_value} = \frac{\ln(1 + \text{median\_playtime\_forever} / 60)}{\text{price}}$$
* **Success Target (`1` = Success, `0` = Not Successful):**
  A game is labeled `1` if its `player_value` $\ge$ the dataset median **and** its `positive_ratio` $\ge 0.72$.

### Feature Engineering
1. **Multilingual & Noise Cleaning:** Mapped Steam's numerical JSON tag IDs to text labels, translated foreign genre/tag terms to English, and removed non-game entries (e.g., software, illustration).
2. **Categorical Vectorization:** One-hot encoded genres, Steam categories, and community tags.
3. **Localization:** Engineered a `language_count` feature representing the total number of supported languages per title.

---

Models were evaluated on a 90/10 train test split