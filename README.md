# Neural Topic Modeling on Newsgroup Documents - BERTopic & SentenceTransformers

## Situation & Task
Large unstructured text collections—such as news archives, support tickets, and customer forums—require automated topic discovery to organize themes without manual tagging. The objective of this project was to apply transformer-based topic modeling on **2,000 documents** from the **20 Newsgroups** dataset to extract coherent semantic clusters and visualize inter-topic relationships.

## Action (Tech Stack & Workflow)
* **Tools Used:** Python, BERTopic, SentenceTransformers (`all-MiniLM-L6-v2`), Scikit-learn, Google Colab
* **Text Preprocessing & Embeddings:**
  * Loaded **2,000 training documents** from `fetch_20newsgroups` while stripping email headers, footers, and quotes to prevent metadata leakage.
  * Generated dense semantic document embeddings using the pretrained **`all-MiniLM-L6-v2`** SentenceTransformer model.
* **Dimensionality Reduction, Clustering & Visualization:**
  * Configured `BERTopic` in `low_memory=True` mode to perform UMAP dimensionality reduction, HDBSCAN clustering, and c-TF-IDF topic representation extraction.
  * Generated an interactive **Intertopic Distance Map** (`visualize_topics()`) across **29+ discovered topics** to inspect cluster separation and keyword weights.

## Result & Key Insights
* **Distinct Semantic Clusters:** Successfully grouped the 2,000 newsgroup posts into coherent thematic clusters—including **Sports/Hockey** (`Topic 0`: 193 docs — *team, game*), **Religion/Philosophy** (`Topic 1`: 154 docs — *jesus*), **Software/DOS Offers** (`Topic 2`: 102 docs — *dos, offer, good*), and **Cryptography/Clipper Chip** (`Topic 3`: 94 docs — *clipper*)—alongside `613` outlier documents (`Topic -1`).
* **Visual Topic Separation:** Mapped **~29 distinct topic clusters** on a 2D Intertopic Distance Map (`D1` vs. `D2`), demonstrating clear semantic separation between technical, sports, and political/religious discussions.

## Repository Structure
* `assignment2.pdf` — Complete Google Colab execution report with code, embedding logs, extracted topic keyword tables, and Intertopic Distance Map visualization
